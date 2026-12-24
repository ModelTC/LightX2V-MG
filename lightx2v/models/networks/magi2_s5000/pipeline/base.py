# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The MAGI-2 400B MoE base: the DMD-distilled DiT, sampled conditional-only (CFG 1) by Euler.

Each step is ``x <- x - v(x, t) * (t - t_next)`` on the trainer's shifted-linear schedule
``t' = shift * t / (1 + (shift - 1) * t)``, ``t`` in ``linspace(1, 0, N + 1)``, video and audio with their own shift.
The first ``window_dsa.dense_steps`` steps attend densely, the rest through window dynamic sparse attention.
"""

from __future__ import annotations

from typing import Optional

import os
import contextlib
import torch
import torch.distributed as dist

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.inference_prep import prepare_for_inference
from lightx2v.models.networks.magi2_s5000.config import Magi2Config
from lightx2v.models.networks.magi2_s5000.model.magi2 import build_base
from lightx2v.models.networks.magi2_s5000.common.offload_utils import OffloadMode, OffloadUtils
from lightx2v.models.networks.magi2_s5000.common.pinned_host import release_host_caches
from lightx2v.models.networks.magi2_s5000.distributed import psm
from lightx2v.models.networks.magi2_s5000.common import print_mem_info_rank_0, print_rank_0
from lightx2v.models.networks.magi2_s5000.common.timer import StepTimer

from .data_proxy import Magi2DataProxy
from .schemas import ModelInput
from lightx2v.models.networks.magi2_s5000.distributed.row_groups import head_row_groups
from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import set_attention_row_groups
from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.builder import drop_persistent


def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


# MAGI2_TORCH_PROFILE_STEP=N (MAGI2_TORCH_PROFILE_SR_STEP=N for the SR): profile denoise step N (0-based) of the first
# request with more than N steps, on every rank; rank 0 prints the top kernels by device time and each rank writes
# /out/torch_trace[_sr]_rank<r>.json.
_PROFILE_STEPS = {
    "base": int(os.environ.get("MAGI2_TORCH_PROFILE_STEP", "-1") or -1),
    "sr": int(os.environ.get("MAGI2_TORCH_PROFILE_SR_STEP", "-1") or -1),
}
_profile_done = {"base": False, "sr": False}
_DUMP_DIR = os.environ.get("MAGI2_DUMP_DIR", "")


@contextlib.contextmanager
def _maybe_profile(step: int, steps: int, stage: str = "base"):
    target = _PROFILE_STEPS[stage]
    if target < 0 or _profile_done[stage] or steps <= target or step != target:
        yield
        return
    import torch.distributed as dist
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if hasattr(ProfilerActivity, "PrivateUse1"):
        activities.append(ProfilerActivity.PrivateUse1)
    from lightx2v.models.networks.magi2_s5000.common import section_timer

    PLATFORM.synchronize()
    section_timer.LABEL_IN_PROFILE[0] = True
    try:
        with profile(activities=activities, record_shapes=False, with_stack=os.environ.get("MAGI2_TORCH_PROFILE_STACK") == "1") as prof:
            yield
            PLATFORM.synchronize()
    finally:
        section_timer.LABEL_IN_PROFILE[0] = False
    _profile_done[stage] = True
    rank = dist.get_rank() if dist.is_initialized() else 0
    suffix = "" if stage == "base" else f"_{stage}"
    try:
        prof.export_chrome_trace(f"/out/torch_trace{suffix}_rank{rank}.json")
    except Exception as error:  # noqa: BLE001 - profiling is best effort
        print(f"[torch profile] trace export failed: {error}", flush=True)
    if rank == 0:
        events = prof.key_averages()
        keys = [k for k in ("self_device_time_total", "self_privateuse1_time_total", "self_cuda_time_total") if hasattr(events[0], k)] if len(events) else []
        sort_key = keys[0] if keys else "self_cpu_time_total"
        print(f"[torch profile] {stage} step {step}, sorted by {sort_key}", flush=True)
        print(events.table(sort_by=sort_key, row_limit=40, max_name_column_width=90), flush=True)


class Magi2Base:
    def __init__(self, config: Magi2Config):
        ec = config.evaluation_config
        self.device = str(PLATFORM.device())
        self.model = build_base(config.arch_config, config.engine_config, move_to_device=False)
        # CP over several nodes: heads that do not divide by the CP also split their query rows across nodes.
        set_attention_row_groups(config.arch_config.num_heads_q, head_row_groups(config.arch_config.num_heads_q))
        prepare_for_inference(self.model, OffloadMode.ROUNDTRIP)
        OffloadUtils.setup(self.model, OffloadMode.ROUNDTRIP, self.device)
        release_host_caches()
        self.data_proxy = Magi2DataProxy(ec.data_proxy_config)
        window_dsa = ec.data_proxy_config.window_dsa
        self.dense_steps = 0 if window_dsa is None else window_dsa.dense_steps
        self.video_shift = float(ec.shift)
        self.audio_shift = float(ec.shift if ec.audio_shift is None else ec.audio_shift)
        self.z_dim = ec.z_dim
        print_mem_info_rank_0("[MAGI-2 base] ready")

    def _forward(self, model_input: ModelInput, dense: bool) -> tuple[torch.Tensor, torch.Tensor]:
        cp_shard = (dist.get_rank(psm.get_parallel_group("cp")), psm.get_world_size("cp"))
        rows = self.data_proxy.process_input(model_input, cp_shard=cp_shard, window_dsa_dense=dense)
        output = self.model(*rows, x_dispatched=True, **self.data_proxy.model_kwargs())
        return self.data_proxy.process_output(output)

    def _model_input(self, context, latent, audio_latent, video_t, audio_t, has_first_frame, references) -> ModelInput:
        dev = latent.device
        per_token_video_t = video_t.view(1, 1, 1, 1, 1).expand(1, 1, *latent.shape[2:]).clone()
        if has_first_frame:
            per_token_video_t[:, :, 0] = 0
        audio_tokens = audio_latent.shape[1]
        return ModelInput(
            x_t=latent,
            audio_x_t=audio_latent,
            audio_feat_len=torch.full((1,), audio_tokens, dtype=torch.int32, device=dev),
            txt_feat=context,
            txt_feat_len=torch.full((1,), context.shape[1], dtype=torch.int32, device=dev),
            t=video_t,
            per_token_video_t=per_token_video_t,
            per_token_audio_t=audio_t.view(1, 1, 1).expand(1, audio_tokens, 1).clone(),
            **references,
        )

    @torch.inference_mode()
    def denoise(
        self,
        context: torch.Tensor,
        first_frame: Optional[torch.Tensor],
        latent_shape: tuple[int, int, int],
        audio_length: int,
        steps: int,
        references: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(video latent [1, C, T, H, W], audio latent [1, L, 64]) from the request's seeded noise; ``references``
        are the :class:`ModelInput` ``ref_*`` fields."""
        latent = torch.randn((1, self.z_dim, *latent_shape), dtype=torch.float32, device="cpu").to(self.device)
        audio_latent = torch.randn((1, audio_length, 64), dtype=torch.float32, device="cpu").to(self.device)
        schedule = torch.linspace(1.0, 0.0, steps + 1, device=self.device, dtype=torch.float32)
        video_ts, audio_ts = _shift(schedule, self.video_shift), _shift(schedule, self.audio_shift)

        def with_first_frame(x: torch.Tensor) -> torch.Tensor:
            if first_frame is None:
                return x
            return torch.cat((first_frame[:, :, :1].to(x), x[:, :, 1:]), dim=2)

        pre_adapter = getattr(self.model, "pre_adapter", None)
        if pre_adapter is not None:
            # The text rows are the same every step, so the pre-adapter projects them once.
            pre_adapter.reset_text_projection_cache(enable=True)
        with OffloadUtils.on_device(self.model, OffloadMode.ROUNDTRIP, self.device):
            timer = StepTimer("base denoise", steps)
            for i in range(steps):
                latent = with_first_frame(latent)
                model_input = self._model_input(
                    context,
                    latent,
                    audio_latent,
                    video_ts[i : i + 1],
                    audio_ts[i : i + 1],
                    first_frame is not None,
                    references or {},
                )
                from lightx2v.models.networks.magi2_s5000.model.magi2 import modeling as _modeling

                _modeling.LAYER_DUMP["active"] = i == 0 and steps >= 16
                with _maybe_profile(i, steps):
                    video_v, audio_v = self._forward(model_input, dense=i < self.dense_steps)
                _modeling.LAYER_DUMP["active"] = False
                if _DUMP_DIR and steps >= 16 and (not dist.is_initialized() or dist.get_rank() == 0):
                    # MAGI2_DUMP_DIR: each step's input latent and predicted velocities, to compare parallel layouts.
                    os.makedirs(_DUMP_DIR, exist_ok=True)
                    torch.save({"latent_in": latent.float().cpu(), "video_v": video_v.float().cpu(), "audio_v": audio_v.float().cpu()},
                               os.path.join(_DUMP_DIR, f"step{i:02d}.pt"))
                latent = latent - video_v * (video_ts[i] - video_ts[i + 1])
                audio_latent = audio_latent - audio_v * (audio_ts[i] - audio_ts[i + 1])
                latent = with_first_frame(latent)
                timer.step(i + 1)
            drop_persistent()
        print_rank_0(f"[MAGI-2 base] latent {tuple(latent.shape)}, audio {tuple(audio_latent.shape)}")
        return latent, audio_latent
