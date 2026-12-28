# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 EP shard layout and HIP host-cache lifetime. Set SKIP_PLATFORM_CHECK=1 on CPU."""

import mmap
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from safetensors.torch import save_file

from lightx2v.common.offload.shared_weight_map import consume_weight
from lightx2v.models.networks.magi2.arch_config import Magi2ArchConfig
from lightx2v.models.networks.magi2.checkpoint_io import Magi2ExpertShard, stream_magi2_units
from lightx2v_platform.ops.offload import hygon_dcu


@pytest.fixture
def hip(monkeypatch):
    driver = Mock()
    driver.hipHostRegister.return_value = 0
    driver.hipHostUnregister.return_value = 0
    monkeypatch.setattr(hygon_dcu, "_load_hip", lambda: driver)
    monkeypatch.setattr(torch.cuda, "synchronize", driver.synchronize)
    monkeypatch.setattr(hygon_dcu.psutil, "virtual_memory", lambda: SimpleNamespace(available=2**40))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    return driver


@pytest.mark.parametrize("ep_size", [8, 16])
def test_only_streamed_ep_rows_are_pinned(tmp_path, hip, ep_size):
    shard = Magi2ExpertShard(ep_size=ep_size, ep_rank=ep_size - 1, num_heads=16, num_experts=2)
    rows, width = 32, mmap.PAGESIZE // 32
    w13 = torch.randn(rows, 16, width).bfloat16()
    w2 = torch.randn(rows, width, 8).bfloat16()
    prefix = "block.layers.2.mlp.moe_mlp."
    save_file(
        {
            prefix + "W_gate_up": w13,
            prefix + "W_down": w2,
            prefix + "router.weight": torch.randn(rows, width),
            "block.layers.3.mlp.moe_mlp.W_down": w2.clone(),
        },
        tmp_path / "model.safetensors",
    )
    start, end = shard.row_range
    expected = [torch.stack(w13[start:end].chunk(2, dim=1), dim=2).flatten(1, 2), w2[start:end]]
    size = sum(t.nbytes for t in expected)
    device = torch.device("cuda:0")
    cache = hygon_dcu.HygonHostCache(device, size)
    units = dict(
        stream_magi2_units(
            checkpoint_dir=str(tmp_path),
            mode="official",
            arch_config=Magi2ArchConfig(),
            shard=shard,
            param_dtype=torch.bfloat16,
            device=torch.device("meta"),
            resident_block_indices=frozenset({3}),
            adapters_on_device=True,
            pin_cpu=False,
            materialize_expert=cache.materialize,
        )
    )
    assert cache.registered_bytes == size
    assert hip.hipHostRegister.call_count == 2
    assert units["blocks.3"]["blocks.3.mlp.moe_mlp.experts.w2"].is_meta
    for name, value in zip(("w13_weight", "w2"), expected):
        actual, adopted = consume_weight(units["blocks.2"], "blocks.2.mlp.moe_mlp.experts." + name)
        assert adopted and actual.is_contiguous()
        assert actual.data_ptr() % mmap.PAGESIZE == 0
        assert torch.equal(actual.view(torch.int16), value.view(torch.int16))
        hip.hipHostRegister.assert_any_call(actual.data_ptr(), actual.nbytes, 0)

    cache.close()
    cache.close()
    assert cache.registered_bytes == 0
    assert hip.mock_calls[2] == call.synchronize(device)
    assert hip.hipHostUnregister.call_count == 2


def test_partial_registration_and_cleanup_retry(hip):
    hip.hipHostRegister.side_effect = [0, 2]
    hip.hipHostUnregister.side_effect = [1, 0]
    source = torch.ones(mmap.PAGESIZE // 2, dtype=torch.bfloat16)
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), 3 * source.nbytes)
    first = cache.materialize(source)
    assert cache.materialize(source) is source
    assert cache.materialize(source) is source
    assert hip.hipHostRegister.call_count == 2
    cache.close()
    assert cache.registered_bytes == first.nbytes
    cache.close()
    assert hip.hipHostUnregister.call_args_list == [call(first.data_ptr())] * 2
    assert hip.hipGetLastError.call_count == 2
    assert cache.registered_bytes == 0


def test_budget_counts_all_local_workers(hip):
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), 128 * 2**30)
    source = torch.ones(mmap.PAGESIZE // 2, dtype=torch.bfloat16)
    assert cache.materialize(source) is source
    cache.close()
    assert not hip.mock_calls
