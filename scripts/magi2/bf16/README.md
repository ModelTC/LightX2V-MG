# MAGI-2 / MAGI-2 Preview

[English](README.md) | [简体中文](README_zh.md)

The release and Preview share [WeightModule loading and inference](../README.md). To migrate a preset, update the launch arguments and settings below, then remove `model_variant` from the JSON.

| Old value | Launch argument | JSON changes |
|---|---|---|
| `base` | `--model_cls magi2` | Keep `moe_backend`, using `torch` if previously omitted. Set `vae_decode_parallel=false` and move `video_decoder` into `request_defaults` |
| `preview` | `--model_cls magi2-preview` | Set `moe_backend=grouped`. Move `ep_size` and `magi2_overlap_ep` into `parallel.ep_size` and `parallel.overlap_ep`. Keep `magi2_resident_budget_gb=24` to retain the previous stage budget |

Existing H100 and RTX 5090 presets without `model_variant` keep their quantization and cache settings.

## MAGI-2

Follow the [installation guide](../../../docs/EN/source/getting_started/quickstart.md). The examples target one host with eight 80 GB H100s, 2 TiB of RAM, PyTorch 2.11, FlashAttention 2 and `transformers==5.17.0`. Install the `flash-attn` build for your PyTorch and CUDA versions, plus `av` and `imageio-ffmpeg`.

Follow the [release checkpoint instructions](../README.md#download-weights).

Point `lightx2v_path` at this checkout and `model_path` at the directory containing `base/`, `turbo_vae/`, `vae/`, `ear_vae/` and `text_encoder/`. Symlinks and individual checkpoint path overrides are supported.

The [eight-GPU config](../../../configs/magi2/magi2_8gpu.json) uses the same group for Ulysses SP8 and expert head sharding (EP8). Each shard exceeds 80 GB. Keep `cpu_offload=true`, `offload_granularity=block` and `pin_cpu_memory=true` for double-buffered layer prefetch. The text encoder and VAEs offload separately. Disable `use_compile` and `warmup` independently, or set both to `false` for eager checks. The backbone uses BF16 with FP32 gating, routing, normalization and Euler updates.

The launchers default to the H100 preset. Pass `--config_json` to select the multi-platform BF16 preset. Command-line arguments override script defaults.

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh --config_json configs/magi2/magi2_8gpu.json --seconds 1
bash scripts/magi2/run_magi2_i2av_8gpu.sh --config_json configs/magi2/magi2_8gpu.json --seconds 2
```

The examples use 16 steps and save 720p clips under `save_results/`. The text example requests one second and the first-frame example requests two. Set `--seconds` and `--size HEIGHT WIDTH`. Valid shapes are 720×1280, 1280×720, 832×1120, 1120×832, 960×960 and 640×1472. The output rounds up to 4n−2 frames including a repeated last frame, at 25 fps with 44.1 kHz stereo audio. MP4 output uses H.264 at CRF 17 with the medium preset and no B-frames. The audio track keeps complete AAC packets within the video duration. Set `video_decoder=wan` to use the original Wan decoder.

Keep `vae_decode_parallel=false` when reproducing the previous BF16 results. Parallel decoding changes Wan encoding, Turbo latent scaling and pixel rounding. It also retains the final audio packet when saving MP4.

### MetaX C500

The eight-card launcher uses [SP8, EP8 and block offload](../../../configs/platforms/metax/magi2_8gpu.json). Install FlashAttention 2, Triton, `mcoplib` and `mctlassEx` builds matching your MACA and MetaX PyTorch versions. Use the checkpoint layout above and `transformers==5.17.0`. To compare against the per-expert implementation, set `moe_backend` to `torch`.

On eight 64 GiB C500s, the 1-second 720p preset budgets 56 GiB per card for DiT weights and two prefetch slots (`magi2_block_resident_gb`). Four dense blocks and ten MoE blocks stay on each card. The other 26 blocks transfer 95.85 GiB per rank per step. The host pinned allocator used about 828 GiB across eight ranks in this configuration. Only DiT weights are pinned (`magi2_pin_cpu_weights=true`, `pin_cpu_memory=false`).

The launcher exposes one physical GPU per process before MACA starts, preserving the original ranks and distributing pinned mappings across devices. Set `MAGI2_SINGLE_DEVICE=0` to keep the full device list visible. Keep `magi2_prefetch_wait_on_host=true` with pinned offload on C500. The host waits for the current slot while the next copy can overlap computation.

For longer clips, lower the budget to leave room for activations. This increases host memory use. To restore pageable offload, set `magi2_block_resident_gb=0`, `magi2_pin_cpu_weights=false` and `magi2_prefetch_wait_on_host=false`.

```bash
MAGI2_MODEL_PATH=/path/to/MAGI-2 bash scripts/platforms/metax/run_magi2_8card.sh
```

### Optional kernels

On H100, grouped experts use PyTorch 2.11 `_grouped_mm` and Triton 3.6 tensor descriptors. Fused attention uses FlashAttention 3 with `flash_attn_interface`.

- `moe_backend=grouped` uses the platform's grouped experts. `moe_chunk_size` limits tokens per local head. Smaller chunks reduce peak memory and 0 processes the full sequence. Select `torch` for the per-expert implementation.
- `attention_backend=fused` uses the fused QKV, RoPE and attention path. `fused_ops` enables mHC and SwiGLU7 kernels. For a portable comparison, use `auto`, `false` and `moe_backend=torch`.

For the release and Preview on a single MLU590 host, see the [MLU guide](../../platforms/mlu/MAGI2.md).

### Server and references

```bash
bash scripts/magi2/server/start_server_8gpu.sh --config_json configs/magi2/magi2_8gpu.json --host 127.0.0.1
```

Run the client from another shell. It prints the task ID. All media paths must be readable by the server. Use this loopback service with trusted clients only.

```bash
client=scripts/magi2/server/post_magi2_t2av.py
id=$(python "$client" --seconds 2 --prompt "A dog running along a beach at sunset, with the sound of waves." --output dog.mp4)
curl "http://127.0.0.1:8000/v1/tasks/$id/status"
# After completion
curl -f "http://127.0.0.1:8000/v1/tasks/$id/result" -o dog.mp4

python "$client" --seconds 2 --prompt "The scene comes to life, with gentle camera motion." --image "$PWD/assets/inputs/imgs/img_0.jpg" --output image.mp4
python "$client" --seconds 2 --prompt "A close-up of ref_1." --reference-groups '[{"image_path":"/path/to/reference.jpg"}]' --output ref.mp4
```

`--image` fixes the first frame. Pass an ordered JSON array to `--reference-groups` (`--reference_groups` on the inference CLI). Address each group as `ref_1`, `ref_2`, etc. Use `image_path`, `audio_path` or `video_path` per entry. A video can also have an `audio_path`. Use the same path for both to include its own soundtrack.

### Optional prompt enhancement

Both launchers take the final prompt directly. For prompts without references, use the official MAGI-2 prompt templates with a separate OpenAI-compatible server. This vLLM example uses Qwen3.5-27B without a LoRA. Run the second snippet with the official repository's dependencies. For image conditioning, replace `None` with the first-frame path.

```bash
vllm serve Qwen/Qwen3.5-27B --port 8080 --api-key local --max-model-len 32768
```

```bash
export MAGI2_PE_API_KEY=local MAGI2_PE_BASE_URL=http://127.0.0.1:8080/v1 MAGI2_PE_MODEL=Qwen/Qwen3.5-27B
prompt=$(cd /path/to/MAGI-2-main && python -c 'from inference.prompt_enhancement.enhancer import enhance_prompt; print(enhance_prompt("A dog runs along the beach", None))')
python scripts/magi2/server/post_magi2_t2av.py --seconds 2 --prompt "$prompt" --output enhanced.mp4
```

### Cold start and reproducibility

For a single Linux host, set `"magi2_direct_io_workers": 8` in the release preset to try direct I/O. The default of 0 keeps the safetensors reader. The first rank in each SP group prefetches a shard and the other ranks read their usual row slices from the shared copy. Reserve two additional DiT shards of host memory per group, about 50 GiB for the release checkpoint. The first rank loads Qwen separately. CPU offload requires pinned DiT weights for this option. Unsupported direct reads or inaccessible shared mappings fall back to the original file.

Match `moe_backend`, `attention_backend`, `fused_ops` and the decoder settings when reproducing BF16 results. These presets use 43.066 for audio positions and `highest` for FP32 matrix multiplication. Native H100 presets keep 44100/1024 and `high`. Windowed single-device and parallel decoding differ in pixel rounding and how they trim the final AAC packet.

## MAGI-2 Preview

Set `lightx2v_path`, `model_path`, and `CUDA_VISIBLE_DEVICES` in the selected script. Commands below use repository-relative paths; absolute script paths also work.

### Environment and weights

Complete the [environment setup](../../../docs/EN/source/getting_started/quickstart.md) and download the model weights:

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/MAGI-2-preview
```

Keep `model_path` pointed at the downloaded `MAGI-2-preview` directory.

### Basic tasks

| Task | Script | Config |
| --- | --- | --- |
| Text to audio-video (`t2av`) | [run_magi2_preview_t2av_8gpu.sh](../../magi2_preview/run_magi2_preview_t2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |
| Image-text to audio-video (`i2av`) | [run_magi2_preview_i2av_8gpu.sh](../../magi2_preview/run_magi2_preview_i2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |

```bash
bash scripts/magi2_preview/run_magi2_preview_t2av_8gpu.sh --config_json configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json
bash scripts/magi2_preview/run_magi2_preview_i2av_8gpu.sh --config_json configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json
```

Pass `--prompt`, `--image_path`, `--seed` or `--save_result_path` to override the script defaults. Always keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (already set in `scripts/base/base.sh`) for 80 GB GPUs.

### Server and requests

Edit `lightx2v_path` and `model_path` in [start_server_preview_8gpu.sh](../../magi2_preview/server/start_server_preview_8gpu.sh), then start the 8-GPU HTTP server:

```bash
bash scripts/magi2_preview/server/start_server_preview_8gpu.sh --config_json configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json
```

For `t2av` and `i2av`, omitted settings use the server defaults. Use `--infer-steps`, `--refiner-steps`, `--size HEIGHT WIDTH` or `--no-refiner` to override them.

```bash
python scripts/magi2_preview/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2_preview/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```
