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

### Resident inference on 8 or 16 DCUs

Each rank loads one model, warms up at the requested shape and serves T2AV requests sequentially. Both presets use BF16, 16 Euler steps, TurboVAE and stereo audio. The writer trims decoder padding before muxing to produce exactly 125 frames at 1280×720, 25 fps and 5 seconds.

For a single 8-DCU node, run the following in the DTK environment. Use a fresh output directory for each benchmark.

```bash
export MODEL_PATH=/path/to/MAGI-2-Dev
export OUTPUT_DIR=/path/to/new-run
bash scripts/magi2/server/start_hygon_resident.sh --benchmark
```

For two nodes, set the same path variables on both hosts. Use matching code and checkpoints and configure RCCL connectivity. Replace `node0` with the reachable address of the first host. Run the following on each host with `NODE_RANK=0` on the first and `NODE_RANK=1` on the second. Set `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` and the RDMA plugin for your fabric.

```bash
export NNODES=2 MASTER_ADDR=node0 MASTER_PORT=29500
export NODE_RANK=0
bash scripts/magi2/server/start_hygon_resident.sh --benchmark
```

Omit `--benchmark` on every host to serve a local queue. Only global rank zero accesses the output directory. Wait for `ready` in `status.json`, then atomically rename a request into `pending/`. Use unique identifiers for filenames. The worker takes jobs in lexical order, marks active jobs with `.running` and invalid requests with `.rejected`. Creating `STOP` stops the service after the current request and leaves pending jobs in place.

```bash
cd "$OUTPUT_DIR"
cat status.json
printf '%s\n' '{"prompt":"A blue train moves through a green valley, soft wheel sounds.","seed":44}' >pending/train_01.tmp
mv pending/train_01.tmp pending/train_01.json
# After train_01.json and train_01.mp4 appear in OUTPUT_DIR
touch STOP
```

The benchmark exits after the shoreline, toy car and train samples. Distinct prompts avoid hits in the eight-entry text-only cache. Each JSON reports the slowest rank's 16-step denoising and end-to-end times including encoding and MP4 output, plus peak PyTorch allocated and reserved bytes per rank. Loading and warmup are excluded.

The 8-DCU preset uses SP8/EP8 with 10 resident blocks. The 16-DCU preset uses SP16/EP16 with 14 resident blocks. Both set `cpu_offload=true` and `offload_granularity=block`. The input and output adapters and blocks 0, 1, 38 and 39 stay resident. Other resident blocks are spaced across the MoE layers. Each process prefetches streamed blocks into two reusable device slots. The text encoder and VAEs also use CPU offload.

Each test host had 1 TiB of RAM. Both presets disable generic `pin_cpu_weights` and use `magi2_hygon_pin_experts` to register streamed expert matrices with HIP. With 8 DCUs, each process holds 31.96 GiB of resident DiT weights and 110.60 GiB of host weights, including 90 GiB of registered experts. With 16 DCUs these figures are 31.70 and 56.84 GiB. The latter preset also enables `magi2_hygon_pin_dense` to register 17.84 GiB of streamed weights by block alongside 39 GiB of experts per process. Check the `HIP registered` log for each rank. If the host budget or registration fails, the remaining weights use pageable memory. Resident weight figures exclude staging slots, activations and decoders.

Place ranks 0–7 on one host and 8–15 on the other. With `parallel.hygon_all_to_all=kv`, query heads and attention outputs stay within each host. Matching lanes gather K/V across hosts, so each query still attends to the full valid sequence. EP uses hierarchical exchanges. At about 7,216 tokens per rank, `parallel.ep_chunk_size=3700` splits EP into two chunks to overlap transfers with computation. The two-node launcher enables `MAGI2_FUSED_COMBINE=1` to gather inputs directly into the expert workspace and accumulate in FP32 in ascending expert order before casting to BF16. It checks sample rows on first use and falls back on failure. Chunking and reduction order can change rounding.

To run the earlier two-node path, set `parallel.hygon_all_to_all=hybrid`, remove `parallel.ep_chunk_size`, disable `magi2_hygon_pin_dense` and set `MAGI2_FUSED_COMBINE=0` on both hosts. Set `MAGI2_FUSED_ACT=0` separately to disable fused expert activation. The output JSON field `rank0_stage_s` breaks down wall time for text encoding, condition setup, denoising, video and audio decoding, saving and request overhead. The stages sum to rank zero's elapsed time. Top-level `elapsed_s` and `dit_s` use the maximum across ranks for each metric.

#### Resident measurements

MAGI-2-Dev at 1280×720, 25 fps, 5 seconds and 16 steps. We submitted the three benchmark prompts through the resident queue after warmup. The first request still incurred setup costs. Steady times average requests 2 and 3.

| Setup | First | Second | Third | Steady end-to-end | Steady denoising | Peak allocated / reserved per DCU | Sampled peak per DCU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 DCUs | 590.2 s | 458.8 s | 448.6 s | 453.7 s | 441.5 s | 52.75 / 60.12 GiB | 63.39 GiB |
| 16 DCUs, earlier path | 370.0 s | 367.4 s | 366.8 s | 367.1 s | 357.3 s | 49.49 / 60.45 GiB | 61.68 GiB |
| 16 DCUs, optimized | 219.2 s | 214.1 s | 213.6 s | 213.8 s | 199.3 s | 49.49 / 60.64 GiB | 63.33 GiB |

Memory figures are the maximum over all devices during requests 2 and 3. PyTorch records allocations and reservations. We sampled total device usage with `hy-smi` about every 0.7 s. Supplemental 50 ms sampling caught 63.07 GiB during the third request on the earlier 16-DCU path and 63.33 GiB during the second on the optimized path. Budget close to 64 GiB per DCU. The optimized two-node path reduced average latency by 153.2 s (41.7%) relative to the earlier two-node path. The 8-DCU configuration was unchanged, so the comparison against 8 DCUs includes both scaling and implementation changes. Each steady sample has just two requests. Network and host memory affect the results.

For the optimized toy car request, rank zero took 7.82 s for text encoding and distribution, about 0.05 s for setup, 198.95 s for 16 denoising steps, 1.73 s for video decoding, 0.28 s for audio decoding and 5.27 s for saving and synchronization.

A separate HIP event run on the same toy car input sampled 4 earlier and 2 optimized steps across all 16 ranks. Median inter-host exchange and waiting time dropped from 6.71 to 2.02 s per step, including delays from late peers. Port counters showed 82.03 to 43.87 GB sent per host per step. Earlier expert copies took 0.93 s per step, with only 0.04 s outside block execution. Registering the remaining weights brought compute-stream prefetch and slot waits from 4.61 s to under 1 ms. These profiling runs are excluded from the benchmark table.

## Presets

Set `--config_json` to the preset matching your GPU and weights. Adjust duration with `--seconds`, resolution with `--resolution` (540p or 720p) and frame rate with `--fps` (12.5 or 25).

| GPU | Configuration |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + Sparse Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| Hygon BW1000 64 GiB | [BF16, 8 DCUs](../../configs/magi2/hygon_dcu/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 DCUs resident](../../configs/magi2/hygon_dcu/magi2_bw1000_8gpu_resident.json) · [16 DCUs resident](../../configs/magi2/hygon_dcu/magi2_bw1000_16gpu_resident.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 240 GB per GPU | [BF16 fully resident](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |

Dense Sage2 requires `sageattention` with `return_lse=True`. Sparse Sage2 defaults to `sage2_sparsity=0.8` and may affect output quality.

## Quantized weights

For FP8 or NVFP4 weights, see the [quantization skill](../../tools/convert/quantize/SKILL.md#other-models-and-backends).
