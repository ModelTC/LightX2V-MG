# SPDX-License-Identifier: Apache-2.0
"""Optional single-device checks. Run with PLATFORM=metax_cuda DTYPE=BF16."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F


@unittest.skipUnless(os.getenv("PLATFORM") == "metax_cuda" and torch.cuda.is_available(), "requires a MetaX device")
class MetaXRuntimeTest(unittest.TestCase):
    def setUp(self):
        import lightx2v.common.ops  # noqa: F401
        from lightx2v.models.networks.magi2 import kernels

        self.kernels = kernels
        self.generator = torch.Generator(device="cuda").manual_seed(1225)

    def rand(self, *shape):
        return torch.randn(shape, device="cuda", generator=self.generator, dtype=torch.bfloat16)

    def check_relative(self, actual, reference, limit=0.005):
        self.assertEqual(actual.shape, reference.shape)
        self.assertEqual(actual.dtype, reference.dtype)
        self.assertTrue(actual.isfinite().all())
        self.assertLess(float((actual.float() - reference.float()).norm() / reference.float().norm()), limit)

    def test_load_config(self):
        from lightx2v.models.networks.magi2 import checkpoint_io
        from lightx2v.models.networks.magi2.arch_config import Magi2ArchConfig
        from lightx2v.models.runners.magi2.config import load_config

        preset = Path(__file__).resolve().parents[2] / "configs/magi2/c500/magi2_c500_16gpu_sp16_ep16_offload.json"
        with tempfile.TemporaryDirectory() as root, patch.object(checkpoint_io, "resolve_magi2_arch_config", return_value=Magi2ArchConfig()):
            for component in ("base", "text_encoder", "turbo_vae", "vae"):
                (Path(root) / component).mkdir()
            (Path(root) / "vae/Wan2.2_VAE.pth").touch()
            config = load_config(dict(json.loads(preset.read_text()), model_path=root))
            self.assertTrue(config["magi2_paired_kv"])
            self.assertEqual(config["parallel"]["ep_size"], 16)
            # The existing SP8 backends must still use the original attention group.
            for backend in ("flash_attn3", "sage_attn2_sparse"):
                with self.subTest(backend=backend):
                    config = load_config({"model_path": root, "attn_type": backend, "parallel": {"seq_p_size": 8}})
                    self.assertFalse(config["magi2_paired_kv"])
                    self.assertEqual(config["parallel"]["ep_size"], 8)

    def test_block_synchronization(self):
        from lightx2v.models.networks.magi2.infer.offload import transformer_infer as offload

        for cfg, count in (({}, 0), ({"offload_sync_after_block": False}, 0), ({"offload_sync_after_block": True}, 1)):
            with self.subTest(cfg=cfg), patch.object(offload.Magi2TransformerInfer, "__init__", return_value=None), patch.object(offload.Magi2OffloadTransformerInfer, "_init_offload_state"):
                net = offload.Magi2OffloadTransformerInfer(cfg, None)
                with patch.object(offload.Magi2TransformerInfer, "run_block", return_value=42), patch.object(offload.torch_device_module, "synchronize") as sync:
                    self.assertEqual(net.run_block(0, None), 42)
                    self.assertEqual(sync.call_count, count)

    def test_turbo_compile_override(self):
        from lightx2v.models.runners.magi2 import magi2_runner as runner

        for options, expected in (({}, True), ({"vae_use_compile": False}, False), ({"use_compile": False, "vae_use_compile": True}, True)):
            cfg = {"use_compile": True, "base_ckpt": "", "text_encoder_ckpt": "", "video_vae_ckpt": "", "turbo_vae_ckpt": "", **options}
            stub = SimpleNamespace(config=cfg, device=torch.device("cuda"), param_dtype=torch.bfloat16, sp_group=None, ep_group=None, _is_video_decode_rank=True)
            with (
                self.subTest(options=options),
                patch.object(runner, "Magi2Model"),
                patch.object(runner, "Magi2JointQwen35Encoder"),
                patch.object(runner, "Magi2WanImageVAE"),
                patch.object(runner, "load_magi2_turbo_vae") as load,
            ):
                runner.Magi2Runner.load_model(stub)
                self.assertIs(load.call_args.kwargs["use_compile"], expected)

    @torch.no_grad()
    def test_sink_and_padding(self):
        n, used, heads, dim = 256, 241, 8, 128
        q, k, v = self.rand(n, heads, dim), self.rand(n, 1, dim), self.rand(n, 1, dim)
        sinks = torch.linspace(2, 8, heads, device="cuda")
        scale = dim**-0.5
        out = self.kernels._run_metax_fa2_with_sinks(q, k, v, sinks, used, scale, None)
        logits = torch.einsum("thd,sd->ths", q[:used].float(), k[:used, 0].float()) * scale
        scores = torch.cat([logits, sinks.view(1, heads, 1).expand(used, -1, -1)], -1).softmax(-1)
        reference = torch.einsum("ths,sd->thd", scores[..., :-1], v[:used, 0].float())
        self.check_relative(out[:used], reference.bfloat16(), limit=0.01)
        self.assertEqual(out[used:].count_nonzero().item(), 0)

    @torch.no_grad()
    def test_ranked_moe(self):
        k = self.kernels
        gate = torch.randn(256, 512, device="cuda", generator=self.generator) / 512**0.5
        bias = torch.randn(256, device="cuda", generator=self.generator) * 0.05
        up = self.rand(256, 4096, 512) / 512**0.5
        down = self.rand(256, 512, 2048) / 2048**0.5
        tokens = self.rand(257, 1, 512)
        args = (tokens, k.get_gate_bf16x3(gate), gate, bias, up, down)
        routing = dict(top_k=8, route_scale=5.16, route_norm=True, score_func="sigmoid", num_heads=1, num_experts=256)
        reference = k.magi2_mh_moe_ranked_op(*args, **routing)
        metax = dict(routing, moe_backend="metax_mctlass_moe")
        actual = k.magi2_mh_moe_ranked_op(*args, **metax)
        self.check_relative(actual, reference)
        # A 16 MiB Gate/Up budget splits 257 tokens into a full chunk and a one-token tail.
        with patch.dict(os.environ, MAGI2_MOE_MAX_H_GB="0.015625"), patch.object(k, "_mh_moe_torch_route", wraps=k._mh_moe_torch_route) as route:
            chunked = k.magi2_mh_moe_ranked_op(*args, **metax)
            self.assertEqual([call.args[0].shape[0] for call in route.call_args_list], [256, 1])
        self.check_relative(chunked, reference)
        # An explicitly selected backend must reject unsupported routing before launching a kernel.
        for key, value, reason in (("score_func", "softmax", "sigmoid"), ("num_heads", 2, "one.*head"), ("top_k", 4, "top_k"), ("num_experts", 128, "experts")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                k.magi2_mh_moe_ranked_op(*args, **{**metax, key: value})

    @torch.no_grad()
    def test_gelu_consumer(self):
        from lightx2v.utils.registry_factory import FUSED_MOE_REGISTER

        up = self.rand(256, 2048, 512) / 512**0.5
        down = self.rand(256, 512, 2048) / 2048**0.5
        op = FUSED_MOE_REGISTER["metax_mctlass_moe"](up, down, "gelu")
        tokens = self.rand(128, 512)
        ids = torch.arange(8, device="cuda", dtype=torch.int32).expand(128, -1).contiguous()
        weights = torch.rand(128, 8, device="cuda", generator=self.generator).softmax(-1)
        target = torch.empty_like(tokens)
        out = op.apply(tokens, ids, weights, output=target)
        self.assertEqual(out.data_ptr(), target.data_ptr())
        parts = torch.stack([F.linear(F.gelu(F.linear(tokens, up[i])), down[i]) for i in range(8)], dim=1)
        self.check_relative(out, (parts.float() * weights[..., None]).bfloat16().sum(1))


if __name__ == "__main__":
    unittest.main()
