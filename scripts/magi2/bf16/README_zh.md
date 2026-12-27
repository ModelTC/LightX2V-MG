# MAGI-2 / MAGI-2 Preview

[English](README.md) | [简体中文](README_zh.md)

正式版和 Preview 共用 [WeightModule 加载与推理框架](../README_zh.md)。从旧配置迁移时，先按下面的表更新启动命令，再删除 JSON 中的 `model_variant`。

| 旧配置 | 启动参数 | JSON 变更 |
|---|---|---|
| `base` | `--model_cls magi2` | 保留 `moe_backend`，之前未指定时设为 `torch`。设 `vae_decode_parallel=false`，将 `video_decoder` 移入 `request_defaults` |
| `preview` | `--model_cls magi2-preview` | 设 `moe_backend=grouped`，将 `ep_size` 和 `magi2_overlap_ep` 分别移至 `parallel.ep_size` 和 `parallel.overlap_ep`。若需原阶段常驻预算，保留 `magi2_resident_budget_gb=24` |

原有未指定 `model_variant` 的 H100 和 RTX 5090 配置可继续使用。保留现有量化和缓存设置。

## MAGI-2 正式版

先完成[环境安装](../../../docs/ZH_CN/source/getting_started/quickstart.md)。以下示例使用单机 8 张 H100 80 GB、2 TiB 主机内存、PyTorch 2.11、FlashAttention 2 和 `transformers==5.17.0`。安装与 PyTorch 和 CUDA 匹配的 `flash-attn`，并准备 `av` 和 `imageio-ffmpeg`。

按[正式版下载说明](../README_zh.md#下载权重)准备权重。

将脚本的 `lightx2v_path` 和 `model_path` 分别指向仓库及包含 `base/`、`turbo_vae/`、`vae/`、`ear_vae/` 和 `text_encoder/` 的目录。可用软链接复用已有权重。配置文件也支持分别指定各组件的路径。

[8 卡配置](../../../configs/magi2/magi2_8gpu.json) 使用 Ulysses SP8 和 EP8，同一组卡同时切分序列和专家头。每卡的主干权重仍超过 80 GB，请保留 `cpu_offload=true`、`offload_granularity=block` 及 `pin_cpu_memory=true`，以双缓冲预取下一层。文本编码器和 VAE 独立卸载。可单独关闭 `use_compile` 或 `warmup`，复核 eager 精度时将两项均设为 `false`。主干使用 BF16，门控、路由、归一化和 Euler 更新按模型定义使用 FP32。

启动器默认使用 H100 配置。以下命令用 `--config_json` 选择多平台 BF16 配置，命令行参数会覆盖脚本中的默认值。

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh --config_json configs/magi2/magi2_8gpu.json --seconds 1
bash scripts/magi2/run_magi2_i2av_8gpu.sh --config_json configs/magi2/magi2_8gpu.json --seconds 2
```

输出在 `save_results/`。示例用 16 步生成 720p 音视频，文生示例请求 1 秒，图生示例请求 2 秒。可调整 `--seconds` 和 `--size 高 宽`。支持 720×1280、1280×720、832×1120、1120×832、960×960、640×1472。总帧数向上对齐为 4n−2，末帧复制一次，25 fps，44.1 kHz 双声道。保存 MP4 时使用 H.264（CRF 17、medium、无 B 帧），音轨保留视频时长内的完整 AAC 包。要使用原始 Wan 解码器，可设 `video_decoder=wan`。

对齐旧版 BF16 结果时请保留 `vae_decode_parallel=false`。并行解码会改变 Wan 编码、Turbo 反归一化与像素取整方式，保存 MP4 时也会保留最后一个音频包。

### 沐曦 C500

8 卡启动脚本使用 [SP8、EP8 和逐层卸载](../../../configs/platforms/metax/magi2_8gpu.json)。在沐曦 PyTorch 环境中安装匹配 MACA 的 FlashAttention 2、Triton、`mcoplib` 和 `mctlassEx`。保留上述目录结构和 `transformers==5.17.0`。可将 `moe_backend` 改为 `torch` 对照逐专家计算。

8 张 64 GiB C500 生成 1 秒 720p 视频时，每卡给 DiT 权重和两个预取槽预留 56 GiB（`magi2_block_resident_gb`）。4 个稠密层和 10 个 MoE 层常驻，每卡每步搬运其余 26 层的 95.85 GiB 权重。计入分配取整，8 个进程合计约需 828 GiB 锁页内存。`magi2_pin_cpu_weights=true`、`pin_cpu_memory=false` 仅给 DiT 权重锁页。

启动脚本在 MACA 初始化前为每个进程单独指定一张可见卡，保留原有 rank，让各卡分担锁页映射。设置 `MAGI2_SINGLE_DEVICE=0` 可恢复所有卡可见。C500 使用锁页卸载时请保持 `magi2_prefetch_wait_on_host=true`，让主机等当前槽就绪后再提交计算，下一槽仍可并行预取。

生成长视频时请下调显存预算，给激活留出空间，主机内存用量会相应增加。恢复普通内存逐层卸载时，设置 `magi2_block_resident_gb=0`、`magi2_pin_cpu_weights=false` 和 `magi2_prefetch_wait_on_host=false`。

```bash
MAGI2_MODEL_PATH=/path/to/MAGI-2 bash scripts/platforms/metax/run_magi2_8card.sh
```

### 可选算子

在 H100 上，分组专家依赖 PyTorch 2.11 的 `_grouped_mm` 和 Triton 3.6 的 TMA 接口，融合注意力依赖提供 `flash_attn_interface` 的 FlashAttention 3。

- `moe_backend=grouped` 使用平台分组专家。每个本地专家头一次最多处理 `moe_chunk_size` 个 token，0 表示整段处理。较小值可降低显存峰值。设为 `torch` 可使用逐专家实现。
- `attention_backend=fused` 复用融合 QKV、RoPE 和注意力路径。`fused_ops` 控制 mHC 和 SwiGLU7。通用对照配置使用 `auto`、`false` 和 `moe_backend=torch`。

MLU590 的单机正式版和 Preview 请参阅 [MLU 配置](../../platforms/mlu/MAGI2.md)。

### 服务和参考素材

```bash
bash scripts/magi2/server/start_server_8gpu.sh --config_json configs/magi2/magi2_8gpu.json --host 127.0.0.1
```

另开终端提交请求。客户端输出任务 ID。所有媒体路径都需要服务端可读。服务仅监听本机，限可信用户使用。

```bash
client=scripts/magi2/server/post_magi2_t2av.py
id=$(python "$client" --seconds 2 --prompt "A dog running along a beach at sunset, with the sound of waves." --output dog.mp4)
curl "http://127.0.0.1:8000/v1/tasks/$id/status"
# After completion
curl -f "http://127.0.0.1:8000/v1/tasks/$id/result" -o dog.mp4

python "$client" --seconds 2 --prompt "The scene comes to life, with gentle camera motion." --image "$PWD/assets/inputs/imgs/img_0.jpg" --output image.mp4
python "$client" --seconds 2 --prompt "A close-up of ref_1." --reference-groups '[{"image_path":"/path/to/reference.jpg"}]' --output ref.mp4
```

`--image` 固定图生视频的首帧。`--reference-groups`（推理 CLI 为 `--reference_groups`）传 JSON 数组，按顺序对应 `ref_1`、`ref_2` 等。每项可为 `image_path`、`audio_path` 或 `video_path`，视频可附带 `audio_path`。将音频和视频设为同一个路径即可使用视频自带音轨。

### 可选提示词增强

示例直接使用最终提示词。无参考素材时，可在独立的 vLLM 环境启动兼容 OpenAI 的服务，使用官方 MAGI-2 仓库的增强模板。以下以 Qwen3.5-27B 为例，无需 LoRA。第二段在安装了官方依赖的终端执行。图生视频可将 `None` 换成首帧路径。

```bash
vllm serve Qwen/Qwen3.5-27B --port 8080 --api-key local --max-model-len 32768
```

```bash
export MAGI2_PE_API_KEY=local MAGI2_PE_BASE_URL=http://127.0.0.1:8080/v1 MAGI2_PE_MODEL=Qwen/Qwen3.5-27B
prompt=$(cd /path/to/MAGI-2-main && python -c 'from inference.prompt_enhancement.enhancer import enhance_prompt; print(enhance_prompt("A dog runs along the beach", None))')
python scripts/magi2/server/post_magi2_t2av.py --seconds 2 --prompt "$prompt" --output enhanced.mp4
```

### 冷启动与数值复现

单机 Linux 上可在正式版配置中加入 `"magi2_direct_io_workers": 8`。默认值为 0，使用 safetensors 默认读取。开启后，SP 组首个进程使用直接 I/O 预读整片，组内其他进程按原有行范围读取共享副本。每组需要额外预留两份最大 DiT 分片的主机内存，正式版约 50 GiB。Qwen 由首个进程单独加载。使用 CPU 卸载时，DiT 权重需开启锁页。缺少直接 I/O 或共享映射支持时使用原文件读取。

复现旧版 BF16 样例时，应保持 `moe_backend`、`attention_backend`、`fused_ops` 和解码配置一致。该预设的音频位置时钟为 43.066，FP32 矩阵乘法设为 `highest`。原生 H100 预设沿用 44100/1024 和 `high`。单卡分窗解码与并行解码的像素取整和 AAC 尾部处理不同。

## MAGI-2 Preview

在所选脚本中修改 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。以下命令使用仓库相对路径，也可使用脚本的绝对路径。

### 环境与权重

先完成[环境安装](../../../docs/ZH_CN/source/getting_started/quickstart.md)，并下载模型权重：

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/MAGI-2-preview
```

将脚本中的 `model_path` 指向下载好的 `MAGI-2-preview` 完整目录。

### 基础任务

| 任务 | 脚本 | 配置文件 |
| --- | --- | --- |
| 文生音视频（`t2av`） | [run_magi2_preview_t2av_8gpu.sh](../../magi2_preview/run_magi2_preview_t2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |
| 图文生音视频（`i2av`） | [run_magi2_preview_i2av_8gpu.sh](../../magi2_preview/run_magi2_preview_i2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |

```bash
bash scripts/magi2_preview/run_magi2_preview_t2av_8gpu.sh --config_json configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json
bash scripts/magi2_preview/run_magi2_preview_i2av_8gpu.sh --config_json configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json
```

在命令末尾追加 `--prompt`、`--image_path`、`--seed` 或 `--save_result_path` 可覆盖脚本中的默认值。80 GB 显存下运行需保留 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（已在 `scripts/base/base.sh` 中默认导出）。

### 服务与请求

修改 [start_server_preview_8gpu.sh](../../magi2_preview/server/start_server_preview_8gpu.sh) 中的 `lightx2v_path` 和 `model_path` 后，启动 8 卡 HTTP 服务：

```bash
bash scripts/magi2_preview/server/start_server_preview_8gpu.sh --config_json configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json
```

提交 `t2av` 或 `i2av` 请求时，可选用 `--infer-steps`、`--refiner-steps`、`--size 高 宽` 和 `--no-refiner` 覆盖服务端默认值。

```bash
python scripts/magi2_preview/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2_preview/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```
