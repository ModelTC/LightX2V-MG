# SPDX-License-Identifier: Apache-2.0
"""Exact CPU/Gloo checks for BW1000 SP16 and EP16. Set SKIP_PLATFORM_CHECK=1."""

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from lightx2v_platform.ops.a2a.hygon_dcu import HygonMagi2Exchange


def _run_gloo(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, world_size=16, rank=rank, timeout=timedelta(seconds=45))
    try:
        exchange = HygonMagi2Exchange(dist.group.WORLD, "split")
        # Exercise a contiguous SP buffer and a strided EP dispatch/return.
        tokens = torch.arange(7 * 16 * 128, dtype=torch.int32).add_(rank * 1337).short().view(torch.bfloat16).reshape(7, 16, 1, 128)
        send = tokens.transpose(0, 1)
        reference = torch.empty_like(send.contiguous())
        dist.all_to_all_single(reference, send.contiguous())
        for mode in ("split", "packed", "hybrid"):
            exchange.mode = mode
            result = exchange.start(send.contiguous())()
            assert torch.equal(result.view(torch.int16), reference.view(torch.int16))
            # Queue multiple differently sized chunks before consuming the first.
            chunks = [exchange.start(part) for part in send.split(4, dim=1)]
            out = torch.empty_like(tokens)
            for receive, target in zip(chunks, out.split(4)):
                chunk = receive()
                exchange.start(chunk, target=target.transpose(0, 1))()
            assert torch.equal(out.view(torch.int16), tokens.view(torch.int16))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available() or sys.platform == "win32", reason="requires Gloo and POSIX processes")
def test_hierarchical_two_hosts(tmp_path):
    torch.multiprocessing.start_processes(_run_gloo, args=((tmp_path / "store").as_uri(),), nprocs=16, start_method="fork")


def test_bad_mode():
    with pytest.raises(ValueError, match="mode"):
        HygonMagi2Exchange(None, "unknown")


def test_sp16_topology(monkeypatch, tmp_path):
    from lightx2v.models.networks.magi2 import checkpoint_io
    from lightx2v.models.networks.magi2.arch_config import Magi2ArchConfig
    from lightx2v.models.runners.magi2 import config

    monkeypatch.setattr(config, "_require_path", lambda path, label: path)
    monkeypatch.setattr(config, "merge_config", lambda defaults, deployment: defaults | deployment)
    monkeypatch.setattr(checkpoint_io, "resolve_magi2_arch_config", lambda *_: Magi2ArchConfig())

    def load(attention="flash_attn_hygon_dcu", **options):
        parallel = dict({"seq_p_size": 16, "hygon_all_to_all": "hybrid"}, **options)
        return config.load_config({"model_path": str(tmp_path), "attn_type": attention, "parallel": parallel})["parallel"]

    assert load()["ep_size"] == 16
    assert load(seq_p_size=8, hygon_all_to_all="flat")["ep_size"] == 8
    with pytest.raises(ValueError, match="num_query_groups"):
        load("flash_attn3", hygon_all_to_all="flat")
    with pytest.raises(ValueError, match="SP=EP=16"):
        load(ep_size=8)
    with pytest.raises(ValueError, match="unquantized"):
        load(ep_quant_scheme="fp8")
    with pytest.raises(ValueError, match="hygon_all_to_all"):
        load(hygon_all_to_all="unknown")


@pytest.mark.parametrize("ranks", [4, 8, 16])
def test_gqa_head_ownership(monkeypatch, ranks):
    pytest.importorskip("triton")
    from lightx2v.models.networks.magi2 import kernels

    q, k, v = [torch.randn(5, heads, 128) for heads in (64, 8, 8)]
    monkeypatch.setattr(dist, "get_world_size", lambda group: ranks)
    monkeypatch.setattr(kernels, "_sp_exchange", lambda send, *args: send)
    # Identity collective exposes the destination-major send layout.
    actual = kernels._ulysses_packed_qkv_a2a(q, k, v, None)
    for got, x in zip(actual, (q, k, v)):
        repeated = x.repeat_interleave(max(1, ranks // x.size(1)), dim=1)
        expected = torch.cat(repeated.chunk(ranks, dim=1), dim=0)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton-capable accelerator")
def test_triton_packs_sp16_like_sp8():
    pytest.importorskip("triton")
    from lightx2v.models.networks.magi2.kernels import _pack_sp_heads

    tokens = 17
    qkv = torch.randn(tokens, (64 + 16) * 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(2, 3, 128, device="cuda", dtype=torch.bfloat16)
    rope = torch.randn(tokens, 96, device="cuda")
    ids = torch.arange(tokens, device="cuda") % 3
    args = (qkv, *weights, rope, ids, 3, 64, 8, 128, 1e-6)
    packed8 = _pack_sp_heads(*args, 8)
    packed16 = _pack_sp_heads(*args, 16)
    for lane in range(2):
        torch.testing.assert_close(packed16[lane::2, :, :4], packed8[:, :, lane * 4 : lane * 4 + 4], rtol=0, atol=0)
        torch.testing.assert_close(packed16[lane::2, :, 4:], packed8[:, :, 8:], rtol=0, atol=0)
