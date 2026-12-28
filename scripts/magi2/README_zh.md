# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

NVIDIA 环境使用 8 张 GPU，需 PyTorch 2.11+ 和 Triton 3.6+。已验证 Transformers 5.17.0 和 5.27.1。以下命令在仓库根目录执行。

## 下载权重

```bash
src=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$src"
hf download Qwen/Qwen3.5-27B --local-dir "$src/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$src/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$src/ear_vae"
```

## 启动推理

在启动脚本中将 `lightx2v_path` 设为仓库根目录，`model_path` 设为权重目录，然后运行对应命令。默认使用 H100 BF16 配置。

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh      # 文生音视频
bash scripts/magi2/run_magi2_i2av_8gpu.sh      # 首帧图生音视频
bash scripts/magi2/run_magi2_ref_8gpu.sh       # 多模态参考
bash scripts/magi2/server/start_server_8gpu.sh # HTTP 服务
```

启动 HTTP 服务后，可在另一终端运行[文生音视频](server/post_magi2_t2av.py)或[图生音视频](server/post_magi2_i2av.py)示例。

## 海光 BW1000

单机 8 张 64 GiB DCU，使用上面的权重目录结构。文生音视频示例沿用 NVIDIA 脚本的金毛犬海边奔跑提示词和种子 42，设置为 5 秒、1280×720、25 fps、16 步 Euler 采样。

```bash
MODEL_PATH=/path/to/MAGI-2-Dev OUTPUT=save_results/bw1000.mp4 \
  bash scripts/magi2/run_magi2_t2av_hygon_8gpu.sh
```

保留 DTK 镜像配套的 PyTorch、Triton 和 FlashAttention。测试环境使用 DTK 26.04、PyTorch 2.9.0、Triton 3.3.0、FlashAttention 2.6.1、Transformers 5.17.0 和 PyAV 16.1.0。图像加载模块还需要 `pillow-heif`。配置采用 SP8/EP8，10 个 DiT 块常驻显存，其余块从普通主机内存分批加载。测试节点配有 1 TiB 主机内存，请为文本编码器和权重加载预留空间。

海光配置启用 `magi2_reference_precision=true`，按参考实现的顺序合并 BF16 共享专家与路由专家，并对齐 TurboVAE 输入和像素转换。时间坐标使用参考配置的 `audio_latent_fps=43.066`，H.264 编码使用 CRF 17。比较画质时，请固定权重、提示词、种子、时长、帧率、分辨率和解码器。MAGI-2-Dev 是开发权重，生成质量可能与发布版有差异。

在 DTK 环境中执行 `PLATFORM=hygon_dcu python -m pytest -q lightx2v_platform/test/test_magi2_hygon*.py` 可运行数值回归测试，无需加载模型权重。

原生解码器会按时间窗口向上取整。如需精确 5 秒，请将输出裁至 125 帧，每声道保留 220,500 个音频采样点。

```bash
ffmpeg -i save_results/bw1000.mp4 -map 0:v:0 -map 0:a:0 \
  -vf trim=end_frame=125 -af atrim=end_sample=220500 -t 5 \
  -c:v libx264 -crf 12 -preset fast -bf 0 -pix_fmt yuv420p \
  -c:a aac -b:a 192k -movflags +faststart save_results/bw1000_5s.mp4
```

一次 MAGI-2-Dev 实测中，16 步采样共 1,163.4 秒，其中第一步 338.4 秒。每 250 毫秒采集一次显存用量，单卡最高 59.59 GiB。主机内存和权重读取速度会影响耗时。

## 选择配置

将脚本中的 `--config_json` 改为与显卡和权重匹配的配置。用 `--seconds` 设置时长，`--resolution` 选择 540p 或 720p，`--fps` 选择 12.5 或 25。

| GPU | 配置 |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + 稀疏 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| 海光 BW1000 64 GiB | [BF16，8 卡](../../configs/magi2/hygon_dcu/magi2_bw1000_8gpu_sp8_ep8_bf16.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 单卡 240 GB | [BF16 全常驻](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |

稠密 Sage2 需要支持 `return_lse=True` 的 `sageattention`。稀疏 Sage2 默认 `sage2_sparsity=0.8`，可能影响生成质量。

## 量化权重

准备 FP8 或 NVFP4 权重时，请参考[量化 Skill](../../tools/convert/quantize/SKILL.md#other-models-and-backends)。
