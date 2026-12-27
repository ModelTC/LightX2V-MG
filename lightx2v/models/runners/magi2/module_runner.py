# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 and MAGI-2 Preview audio-video runners."""

from __future__ import annotations

import time

import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger

from lightx2v.models.input_encoders.hf.magi2 import ensure_figure_phrase
from lightx2v.models.networks.magi2.modules.kernels import clear_magi2_runtime_caches
from lightx2v.models.networks.magi2.modules.preview_model import Magi2PreviewModel
from lightx2v.models.networks.magi2.modules.refiner_model import Magi2RefinerModel
from lightx2v.models.networks.magi2.packing import (
    AUDIO_LATENT_DIM,
    AUDIO_LATENT_FPS,
    MAGI2_CLIP_SECONDS,
    MAGI2_PREVIEW_FPS,
    MAGI2_REFINER_FPS,
    build_timesteps,
)
from lightx2v.models.runners.magi2.base_magi2_runner import Magi2BaseRunner, torch_device_module
from lightx2v.models.runners.magi2.preview_runner import _MAGI2_BASE_FRAMES, Magi2PreviewBaseRunner, _latent_grid
from lightx2v.models.schedulers.magi2 import apply_guidance
from lightx2v.utils.parallel import sync_rank_errors


class Magi2Runner(Magi2BaseRunner):
    _clear_runtime_caches = staticmethod(clear_magi2_runtime_caches)

    def init_modules(self):
        from lightx2v.models.networks.magi2.modules.model import Magi2Model

        sp = (self.config.get("parallel") or {}).get("seq_p_size", 1)
        if sp != self.world_size:
            raise ValueError(f"MAGI-2 requires seq_p_size={self.world_size} for this launch, got {sp}")
        group = self.config["device_mesh"].get_group("seq_p") if sp > 1 else None
        with sync_rank_errors("MAGI-2 model loading"):
            self.model = Magi2Model(self.config, self.device, group)
            if self.is_main_process:
                from .conditions import Magi2Conditions

                self.conditions = Magi2Conditions(self.config, self.device)
                self.sample_rate = self.conditions.sample_rate

    @torch.no_grad()
    def _run_generation(self, info):
        from lightx2v.models.networks.magi2.magi2_packing import latent_lengths
        from lightx2v.models.networks.magi2.modules.sequence import Magi2Sequence
        from lightx2v.models.networks.magi2.output_spec import MAGI2_FPS, MAGI2_SIZES
        from lightx2v.models.schedulers.magi2 import Magi2EulerScheduler

        if tuple(reversed(info.size)) not in MAGI2_SIZES["720p"].values():
            raise ValueError("MAGI-2 size must be one of the six supported 720p shapes in [height, width] order")
        if not info.prompt:
            raise ValueError("MAGI-2 requires a prompt")
        height, width = info.size
        frames, audio_len = latent_lengths(info.seconds)
        image = info.image_path if info.task == "i2av" else None
        if info.task == "i2av" and not image:
            raise ValueError("MAGI-2 i2av requires image_path")
        cond = self.broadcast_rank0_object(lambda: self.conditions.encode(info.prompt, image, info.reference_groups, height, width), label="MAGI-2 conditioning")
        arch = self.model.arch_config
        grid = (frames, height // arch.vae_stride[1], width // arch.vae_stride[2])
        with sync_rank_errors("MAGI-2 sampling inputs"):
            scheduler = Magi2EulerScheduler(self.config)
            scheduler.init_request(
                num_steps=info.infer_steps,
                video_thw=grid,
                video_channels=arch.video_in_channels,
                audio_tokens=audio_len,
                audio_dim=arch.audio_in_channels,
                device=self.device,
                seed=info.seed,
                first_frame_latent=cond["first_frame"],
            )
            seq = Magi2Sequence(grid, audio_len, cond, self.model, scheduler)
        for i in range(info.infer_steps):
            seq.prepare_step(scheduler, i)
            out = self.model(seq)
            scheduler.step(i, out[: seq.V, : arch.video_in_channels], out[seq.V : seq.V + seq.A])
            if self.is_main_process:
                logger.info(f"[magi2] step {i + 1}/{info.infer_steps}")
        del seq, out
        clear_magi2_runtime_caches()
        frames_thwc = audio = None
        with sync_rank_errors("MAGI-2 decoding"):
            if self.is_main_process:
                if self.config.get("magi2_block_resident_gb", 0):
                    self.model.release_block_buffers()
                video = scheduler.video_latents.T.reshape(arch.video_in_channels, *grid).contiguous()
                frames_thwc = self.conditions.decode_video(video)
                audio = self.conditions.decode_audio(scheduler.audio_latents)
                if not info.return_result_tensor:
                    # Match FFmpeg -shortest by keeping complete AAC packets within the video duration.
                    packets = int(len(frames_thwc) * self.sample_rate / MAGI2_FPS / 1024)
                    audio = audio[:, : packets * 1024]
        return frames_thwc, audio, MAGI2_FPS

    def warmup(self):
        if not self.config["warmup"]:
            return
        logger.info("[Warmup] Starting MAGI-2 startup warmup")
        info = self.create_input_info({"task": "i2av", "prompt": "A golden retriever runs along a beach at sunset.", "seed": 0, "infer_steps": 1})
        info.image_path = Image.new("RGB", tuple(reversed(info.size)))
        try:
            self._run_generation(info)
        finally:
            self.end_run()
            torch_device_module.empty_cache()
        logger.info("[Warmup] MAGI-2 warmup completed")

    def close(self):
        if hasattr(self, "model"):
            self.model.close()
        super().close()


class Magi2PreviewRunner(Magi2PreviewBaseRunner):
    """Runner for sand-ai/MAGI-2-preview (T2AV and TI2V)."""

    _WARMUP_PROMPTS = (
        "A golden retriever runs along a sunlit sandy beach at sunset, waves crashing softly.",
        "A red classic car drives smoothly down a misty mountain road surrounded by pine trees.",
    )

    _clear_runtime_caches = staticmethod(clear_magi2_runtime_caches)

    def load_model(self) -> None:
        self.preview_model = Magi2PreviewModel(
            checkpoint_dir=self.config["preview_ckpt"],
            config=self.config,
            device=self.device,
            param_dtype=torch.bfloat16,
            sp_group=self.sp_group,
            ep_group=self.ep_group,
        )
        if self.config["load_refiner"]:
            self.refiner_model = Magi2RefinerModel(
                checkpoint_dir=self.config["refiner_ckpt"],
                config=self.config,
                device=self.device,
                param_dtype=torch.bfloat16,
                sp_group=self.sp_group,
            )

        self._load_codecs()
        if self.is_main_process:
            self.sample_rate = self.audio_vae.sample_rate

    def _gather_cfg(self, pred: torch.Tensor):
        pair = pred.new_empty((2, *pred.shape))
        dist.all_gather_into_tensor(pair, pred.contiguous(), group=self.cfg_group)
        return pair.unbind(0)

    def _denoise_stage(
        self,
        model,
        prompt_embeds,
        neg_embeds,
        *,
        video_scale,
        audio_scale=1.0,
        skimmed_scale=None,
        ref_patches=None,
        ref_special=None,
        ref_latent_hw=(),
        ref_patch_counts=(),
    ):
        scheduler = self.scheduler
        audio_tokens = scheduler.audio_latents.shape[0] if scheduler.audio_latents is not None else 0
        use_guidance = neg_embeds is not None and (video_scale > 1.0 or (audio_tokens > 0 and audio_scale > 1.0))
        parallel_cfg = use_guidance and self.cfg_group is not None
        branches = (prompt_embeds, neg_embeds) if use_guidance else (prompt_embeds,)
        if parallel_cfg:
            branches = (branches[self.cfg_rank],)

        inputs = []
        for embeds in branches:
            layout, coords = self._build_packed_inputs(
                video_thw=scheduler.active_grid,
                audio_tokens=audio_tokens,
                text_tokens=embeds.shape[0],
                ref_latent_hw=ref_latent_hw,
                ref_patch_counts=ref_patch_counts,
            )
            inputs.append((embeds, layout, coords))

        def predict(branch, step_t):
            embeds, layout, coords = branch
            timestep = build_timesteps(layout=layout, video_t=step_t, audio_t=step_t) if model is self.preview_model else None
            return model(
                video_latents=scheduler.video_latents,
                audio_latents=scheduler.audio_latents,
                text_embeds=embeds,
                layout=layout,
                coords=coords,
                timestep=timestep,
                ref_patches=ref_patches,
                ref_special=ref_special,
            )

        for step_t in scheduler.timesteps:
            pred_v, pred_a = predict(inputs[0], step_t)
            if use_guidance:
                if parallel_cfg:
                    pred_v, uncond_v = self._gather_cfg(pred_v)
                    if pred_a is not None:
                        pred_a, uncond_a = self._gather_cfg(pred_a)
                else:
                    uncond_v, uncond_a = predict(inputs[1], step_t)
                pred_v = apply_guidance(latent=scheduler.video_latents, cond=pred_v, uncond=uncond_v, guidance_scale=video_scale, skimmed_scale=skimmed_scale)
                if pred_a is not None:
                    pred_a = apply_guidance(latent=scheduler.audio_latents, cond=pred_a, uncond=uncond_a, guidance_scale=audio_scale, skimmed_scale=skimmed_scale)
            scheduler.step(step_t, pred_v, pred_a)

    def _run_generation(self, input_info):
        target_h, target_w = input_info.size
        preview_h, preview_w = input_info.preview_size
        req_enable_refiner = input_info.enable_refiner and (target_h, target_w) != (preview_h, preview_w)
        if req_enable_refiner and self.refiner_model is None:
            raise ValueError("enable_refiner=True requires load_refiner=true at startup")
        prompt = input_info.prompt
        if not prompt.strip():
            raise ValueError("MAGI-2 requires a non-empty prompt")
        if input_info.task == "i2av":
            if not input_info.image_path:
                raise ValueError("MAGI-2 i2av requires image_path")
            prompt = ensure_figure_phrase(prompt)
        use_guidance = self.config["enable_cfg"] and (
            input_info.guidance_scale > 1.0 or (input_info.generate_audio and input_info.audio_guidance_scale > 1.0) or (req_enable_refiner and input_info.refiner_guidance_scale > 1.0)
        )

        torch_device_module.reset_peak_memory_stats(self.device)
        t_total_start = time.perf_counter()
        timings: dict[str, float] = {}
        swap_time = 0.0

        def _mark(name: str, t0: float) -> float:
            torch_device_module.synchronize(self.device)
            dt = time.perf_counter() - t0
            timings[name] = dt
            return time.perf_counter()

        t0 = time.perf_counter()
        if self.stage_offload and self.refiner_model is not None:
            self.refiner_model.offload_to_cpu()

        ref_patches, ref_latent_hw, ref_patch_counts = self._encode_ref_images(
            input_info.image_path if input_info.task == "i2av" else None,
            preview_height=preview_h,
            preview_width=preview_w,
        )
        prompt_embeds, neg_embeds, ref_special = self.text_encoder.encode(
            prompt=prompt,
            negative_prompt=input_info.negative_prompt,
            use_guidance=use_guidance,
            num_ref_images=len(ref_patch_counts),
        )
        t0 = _mark("text_encode", t0)

        if self.stage_offload:
            self.preview_model.load_to_device()
            swap_time += time.perf_counter() - t0
            t0 = time.perf_counter()

        preview_arch = self.preview_model.arch_config
        preview_thw = _latent_grid(height=preview_h, width=preview_w, frames=_MAGI2_BASE_FRAMES, vae_stride=preview_arch.vae_stride)
        audio_latent_fps = float(self.config.get("audio_latent_fps", AUDIO_LATENT_FPS))
        audio_tokens = round(MAGI2_CLIP_SECONDS * audio_latent_fps) if input_info.generate_audio else 0

        self.scheduler.init_preview(
            num_steps=input_info.infer_steps,
            preview_thw=preview_thw,
            video_channels=preview_arch.video_in_channels,
            audio_tokens=audio_tokens,
            audio_dim=AUDIO_LATENT_DIM,
            device=self.device,
            seed=input_info.seed,
        )

        self._denoise_stage(
            self.preview_model,
            prompt_embeds,
            neg_embeds,
            video_scale=input_info.guidance_scale,
            audio_scale=input_info.audio_guidance_scale,
            skimmed_scale=input_info.skimmed_guidance_scale if input_info.use_skimmed_guidance else None,
            ref_patches=ref_patches,
            ref_special=ref_special,
            ref_latent_hw=ref_latent_hw,
            ref_patch_counts=ref_patch_counts,
        )
        t0 = _mark("stage1_preview", t0)

        if req_enable_refiner:
            clear_magi2_runtime_caches()
            torch_device_module.empty_cache()
            assert self.refiner_model is not None
            if self.stage_offload:
                self.preview_model.offload_to_cpu()
                self.refiner_model.load_to_device()
                swap_time += time.perf_counter() - t0
                t0 = time.perf_counter()
            timings["stage_swap"] = swap_time

            refiner_arch = self.refiner_model.arch_config
            target_thw = _latent_grid(height=target_h, width=target_w, frames=_MAGI2_BASE_FRAMES, vae_stride=refiner_arch.vae_stride)
            self.scheduler.prepare_refiner_handoff(target_thw=target_thw, num_steps=input_info.refiner_steps, device=self.device)
            self._denoise_stage(self.refiner_model, prompt_embeds, neg_embeds, video_scale=input_info.refiner_guidance_scale)

            if self.stage_offload:
                self.refiner_model.offload_to_cpu()
            t0 = _mark("stage2_refiner", t0)

        clear_magi2_runtime_caches()
        torch_device_module.empty_cache()

        frames_thwc = None
        if self.turbo_vae is not None or self.is_main_process:
            t_lat, h_lat, w_lat = self.scheduler.active_grid
            video_grid = self.scheduler.video_latents.reshape(t_lat, h_lat, w_lat, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            if self.turbo_vae is not None:
                frames_thwc = self.turbo_vae.decode_to_uint8(video_grid, parallel=self.config["vae_decode_parallel"], owned_output=getattr(input_info, "return_result_tensor", False))
            else:
                if self.stage_offload:
                    self.preview_model.offload_to_cpu()
                frames_thwc = self.image_vae.decode_to_uint8(video_grid)
        t0 = _mark("video_decode", t0)

        audio_latents = self.scheduler.preview_audio_latents if req_enable_refiner else self.scheduler.audio_latents
        audio_waveform = None
        if self.is_main_process and audio_latents is not None and audio_latents.numel() > 0:
            assert self.audio_vae is not None
            audio_waveform = self.audio_vae.decode(audio_latents)
        _mark("audio_decode", t0)

        timings["total"] = time.perf_counter() - t_total_start
        if self.is_main_process:
            peak_gb = torch_device_module.max_memory_allocated(self.device) / (1024**3)
            summary = " ".join(f"{k}={v:.2f}s" for k, v in timings.items())
            logger.info(f"[magi2] stage timings: {summary} peak_vram={peak_gb:.2f}GiB")

        fps = float(MAGI2_REFINER_FPS if req_enable_refiner else MAGI2_PREVIEW_FPS)
        return frames_thwc, audio_waveform, fps

    def clear_warmup_state(self) -> None:
        self.end_run()
        torch_device_module.empty_cache()

    def warmup(self) -> None:
        if not self.config["warmup"]:
            return
        logger.info("[Warmup] Starting MAGI-2 startup warmup...")
        for task, prompt in zip(self.supported_tasks, self._WARMUP_PROMPTS, strict=True):
            info = self.create_input_info({"task": task, "seed": 0, "prompt": prompt, "infer_steps": 2, "refiner_steps": 1})
            if self.refiner_model is None:
                info.enable_refiner = False
            if task == "i2av":
                height, width = info.preview_size
                info.image_path = Image.new("RGB", (width, height))
            try:
                self._run_generation(info)
                if self.world_size > 1:
                    dist.barrier()
            finally:
                self.clear_warmup_state()

        if self.stage_offload:
            self.preview_model.load_to_device()

        logger.info("[Warmup] MAGI-2 warmup completed")
        self._maybe_freeze_gc()
