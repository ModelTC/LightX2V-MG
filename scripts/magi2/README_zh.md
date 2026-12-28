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

### 8 卡和 16 卡常驻推理

常驻入口为每个进程加载一次模型，使用目标尺寸预热一轮，随后串行处理文生音视频请求。两种配置均使用 BF16、16 步 Euler、TurboVAE 和立体声音频。写入 MP4 前裁掉解码器多出的尾帧和音频，输出 1280×720、25 fps、125 帧、5 秒。

在 DTK 环境下用以下命令测单机 8 卡。每次基准测试使用新的输出目录。

```bash
export MODEL_PATH=/path/to/MAGI-2-Dev
export OUTPUT_DIR=/path/to/new-run
bash scripts/magi2/server/start_hygon_resident.sh --benchmark
```

双机时，两台主机都设置上面的路径变量，使用相同代码、权重和可互通的 RCCL 网络。将 `node0` 换为第一台机器可达的地址。第一台设 `NODE_RANK=0`，第二台设 `NODE_RANK=1`，分别运行以下命令。按网络环境设置 `NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA` 和 RDMA 插件。

```bash
export NNODES=2 MASTER_ADDR=node0 MASTER_PORT=29500
export NODE_RANK=0
bash scripts/magi2/server/start_hygon_resident.sh --benchmark
```

去掉两端的 `--benchmark` 即进入常驻队列模式。仅全局 rank 0 读写输出目录。等 `status.json` 显示 `ready` 后，将请求原子改名到 `pending/`。文件名使用唯一标识符，队列按字典序读取。处理中后缀为 `.running`，格式错误的请求改为 `.rejected`。创建 `STOP` 会在当前请求完成后停止服务，保留未处理请求。

```bash
cd "$OUTPUT_DIR"
cat status.json
printf '%s\n' '{"prompt":"A blue train moves through a green valley, soft wheel sounds.","seed":44}' >pending/train_01.tmp
mv pending/train_01.tmp pending/train_01.json
# 等待输出目录中出现 train_01.json 和 train_01.mp4 后再停机
touch STOP
```

基准模式依次生成海边金毛、玩具车和火车三个样片后退出。各请求使用不同提示词，均未命中容量为 8 的纯文本缓存。每条 JSON 记录最慢进程的 16 步采样时间、含编码和写文件的端到端时间，以及各卡的 PyTorch 峰值分配和预留字节数。加载和预热时间单独排除。

8 卡使用 SP8/EP8 和 10 个常驻块，16 卡使用 SP16/EP16 和 14 个常驻块。双机的 `parallel.hygon_all_to_all=hybrid` 按消息大小选择分层交换，设为 `flat` 可使用标准全局交换。主机每节点配备 1 TiB 内存，测试时允许锁页。请检查日志中的 `HIP registered`。主机内存不足或注册失败时，未注册的专家权重使用普通内存。设 `MAGI2_FUSED_ACT=0` 可关闭专家融合激活。

#### 常驻服务实测

MAGI-2-Dev，1280×720，25 fps，5 秒，16 步。每组预热后向常驻队列提交上面三个样例。首条仍有首次执行开销，稳定值取第 2、3 条均值。

| 配置 | 首条 | 第 2 条 | 第 3 条 | 稳定端到端 | 稳定采样 | 单卡峰值分配 / 预留 | 单卡显存采样峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 卡 | 590.2 s | 458.8 s | 448.6 s | 453.7 s | 441.5 s | 52.75 / 60.12 GiB | 63.39 GiB |
| 16 卡 | 370.0 s | 367.4 s | 366.8 s | 367.1 s | 357.3 s | 49.49 / 60.45 GiB | 61.68 GiB |

表中显存取后两条请求内所有卡的最大值。分配和预留由 PyTorch 记录，整卡用量由 `hy-smi` 每约 0.7 秒采样一次。额外的 50 毫秒设备采样在 16 卡第三条解码时捕获到 63.07 GiB。两组都应按接近 64 GiB 预留空间。此次双机耗时下降 19.1%，每条占用的卡分钟数增加 61.8%。样本量有限，实际耗时受网络和主机内存影响。

## 选择配置

将脚本中的 `--config_json` 改为与显卡和权重匹配的配置。用 `--seconds` 设置时长，`--resolution` 选择 540p 或 720p，`--fps` 选择 12.5 或 25。

| GPU | 配置 |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + 稀疏 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| 海光 BW1000 64 GiB | [BF16，8 卡](../../configs/magi2/hygon_dcu/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 卡常驻](../../configs/magi2/hygon_dcu/magi2_bw1000_8gpu_resident.json) · [16 卡常驻](../../configs/magi2/hygon_dcu/magi2_bw1000_16gpu_resident.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 单卡 240 GB | [BF16 全常驻](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |

稠密 Sage2 需要支持 `return_lse=True` 的 `sageattention`。稀疏 Sage2 默认 `sage2_sparsity=0.8`，可能影响生成质量。

## 量化权重

准备 FP8 或 NVFP4 权重时，请参考[量化 Skill](../../tools/convert/quantize/SKILL.md#other-models-and-backends)。
