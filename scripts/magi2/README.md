# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

For NVIDIA, run from the LightX2V repository root with 8 GPUs, PyTorch 2.11+ and Triton 3.6+. Tested with Transformers 5.17.0 and 5.27.1.

## Download weights

```bash
src=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$src"
hf download Qwen/Qwen3.5-27B --local-dir "$src/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$src/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$src/ear_vae"
```

## Run inference

In the launcher, set `lightx2v_path` to the repository root and `model_path` to the weights directory. Run the corresponding command below. The default preset is H100 BF16.

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh      # Text to audio and video
bash scripts/magi2/run_magi2_i2av_8gpu.sh      # First frame to audio and video
bash scripts/magi2/run_magi2_ref_8gpu.sh       # Multimodal references
bash scripts/magi2/server/start_server_8gpu.sh # HTTP server
```

For the HTTP server, try the [text](server/post_magi2_t2av.py) or [image](server/post_magi2_i2av.py) client in another terminal.

## Hygon BW1000

For single-node BF16 T2AV, use eight 64 GiB DCUs and the checkpoint layout above. The example uses the same golden retriever prompt and seed (42) as the NVIDIA launcher, with a 5-second request at 1280×720, 25 fps and 16 Euler steps.

```bash
MODEL_PATH=/path/to/MAGI-2-Dev OUTPUT=save_results/bw1000.mp4 \
  bash scripts/magi2/run_magi2_t2av_hygon_8gpu.sh
```

Use the DTK image's PyTorch, Triton and FlashAttention builds. The test environment used DTK 26.04, PyTorch 2.9.0, Triton 3.3.0, FlashAttention 2.6.1, Transformers 5.17.0 and PyAV 16.1.0. Install `pillow-heif` for the image loader. The preset uses SP8/EP8, keeps ten DiT blocks resident and streams the remaining blocks from pageable host memory. The test node had 1 TiB of RAM. Leave enough free memory for the text encoder and checkpoint loading.

The BW1000 preset sets `magi2_reference_precision=true` to match the reference BF16 addition order for the shared and routed experts and the TurboVAE input and pixel conversions. It uses the reference temporal coordinate scale (`audio_latent_fps=43.066`) and H.264 CRF 17. For a quality comparison, keep the checkpoint, prompt, seed, duration, frame rate, resolution and decoder identical. MAGI-2-Dev is a development checkpoint whose output quality can differ from the release weights.

Run `PLATFORM=hygon_dcu python -m pytest -q lightx2v_platform/test/test_magi2_hygon*.py` in the DTK environment to check the numerical regressions without loading model weights.

The native decoder rounds up to the next temporal window. For an exact 5-second deliverable, trim the output to 125 frames and 220,500 audio samples per channel.

```bash
ffmpeg -i save_results/bw1000.mp4 -map 0:v:0 -map 0:a:0 \
  -vf trim=end_frame=125 -af atrim=end_sample=220500 -t 5 \
  -c:v libx264 -crf 12 -preset fast -bf 0 -pix_fmt yuv420p \
  -c:a aac -b:a 192k -movflags +faststart save_results/bw1000_5s.mp4
```

On one MAGI-2-Dev run, the 16 sampling steps took 1,163.4 s including 338.4 s for the first step. Peak device memory was 59.59 GiB on the busiest card, sampled every 250 ms. Host memory and checkpoint I/O affect these timings.

## Presets

Set `--config_json` to the preset matching your GPU and weights. Adjust duration with `--seconds`, resolution with `--resolution` (540p or 720p) and frame rate with `--fps` (12.5 or 25).

| GPU | Configuration |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + Sparse Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| Hygon BW1000 64 GiB | [BF16, 8 DCUs](../../configs/magi2/hygon_dcu/magi2_bw1000_8gpu_sp8_ep8_bf16.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 240 GB per GPU | [BF16 fully resident](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |

Dense Sage2 requires `sageattention` with `return_lse=True`. Sparse Sage2 defaults to `sage2_sparsity=0.8` and may affect output quality.

## Quantized weights

For FP8 or NVFP4 weights, see the [quantization skill](../../tools/convert/quantize/SKILL.md#other-models-and-backends).
