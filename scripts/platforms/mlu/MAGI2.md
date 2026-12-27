# MAGI-2 on MLU590

Use eight 80 GB MLU590 cards in one host. Install the Cambricon builds of PyTorch, torch_mlu and torch_mlu_ops for the same runtime. The tested environment uses PyTorch 2.13.0, torch_mlu 1.34.1, torch_mlu_ops 1.13.0, Triton 3.4.0+mlu2.1.3 and Transformers 5.17.0. Install the [MAGI-2 dependencies and checkpoints](../../magi2/modules/README.md) using the MLU PyTorch environment. CUDA FlashAttention is not needed.

Set `MAGI2_MODEL_PATH` to the checkpoint directory. For Preview, edit `lightx2v_path` and `model_path` in its launcher. Both launchers select `cambricon_mlu` and use CNCL. Run one at a time on a host.

## MAGI-2

`model_path` must contain `base`, `text_encoder`, `vae`, `turbo_vae` and `ear_vae`. Symlinks are supported. The [configuration](../../../configs/platforms/mlu/magi2_8gpu.json) shares one eight-card group for Ulysses sequence parallelism and expert head parallelism. Leave block offload and pinned host memory enabled. Each rank's weight shard exceeds the capacity of one card. The text encoder and VAEs move onto the first card in separate stages.

```bash
bash scripts/platforms/mlu/run_magi2_8card.sh
```

The 720p, one-second preset reserves 72 GiB per card for weights and prefetch buffers. On MLU590 with SP8 and EP8 this keeps 18 of the 40 blocks resident and streams 81.11 GiB per card per step. For longer clips or less free memory, reduce `magi2_block_resident_gb`. Set it to `0` to stream all blocks.

With `magi2_preallocate_experts` enabled, each worker reserves the pinned buffers for its offloaded expert matrices before reading the checkpoint shards. This gives the weights priority over the file cache on the local NUMA node. These buffers hold the weights for all steps. Set the flag to `false` to allocate each matrix as it is loaded.

By default, the launcher inherits CPU and memory placement. On a NUMA host, check `cnmon topo -m` and `numactl -H`. To bind workers, set both lists in local rank order and install `numactl`. Each entry selects the CPU cores or memory nodes for one worker. For example, on a host where pairs of cards are attached to nodes 2, 3, 5 and 7, spread the pinned weights over two nodes per pair within the same socket.

```bash
export MAGI2_CPU_LISTS="32-39 40-47 48-55 56-63 80-87 88-95 112-119 120-127"
export MAGI2_NUMA_NODES="0,2 0,2 1,3 1,3 4,5 4,5 6,7 6,7"
bash scripts/platforms/mlu/run_magi2_8card.sh
```

Adjust both lists for the host topology and visible device order. Unset both variables to restore the default placement.

The grouped MoE kernel uses 16384 tokens per head and chunk. Set `moe_chunk_size` to a smaller value to reduce peak memory, or set it to 0 for a single chunk. Set `moe_backend` to `torch` to compare with the portable implementation.

The example runs 16 Euler steps at 1280×720. The one-second request produces 26 frames at 25 fps and stereo audio at 44.1 kHz. To fix the first frame, edit the script to use `--task i2av` with `--image_path`. See the [MAGI-2 guide](../../magi2/modules/README.md) for reference groups.

### Sharding and lossless expert transfers

For MAGI-2 on eight MLU590s, set `parallel.shard_linear` to `true` to keep one row shard of each shared BF16 linear weight per rank. Each layer gathers the full matrix over the sequence group before the original matrix multiplication. The expert partitions stay unchanged.

To reduce host transfers further, set `magi2_pack_experts` to `true` at the top level. This requires pinned block offload. During loading, each worker packs its offloaded BF16 expert matrices into pinned buffers. The prefetch stream restores the original bits in the existing device slots before each layer runs. Resident experts stay in BF16. Packing adds one-time CPU work and takes precedence over `magi2_preallocate_experts` for the offloaded matrices.

Both settings are optional. Leave them unset to use the standard preset. To try both with a separate configuration file, run the following from the repository root after setting the model path and CPU affinity.

```bash
python - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("configs/platforms/mlu/magi2_8gpu.json").read_text())
config["parallel"]["shard_linear"] = True
config["magi2_pack_experts"] = True
Path("magi2_packed.json").write_text(json.dumps(config, indent=2))
PY
MAGI2_CONFIG="$PWD/magi2_packed.json" bash scripts/platforms/mlu/run_magi2_8card.sh
```

## MAGI-2 Preview

Point `model_path` to the Preview checkpoint. The [Preview configuration](../../../configs/platforms/mlu/magi2_preview_8gpu.json) uses CFG2, SP4, EP4 and stage offload. The first stage produces a low-resolution clip. The Refiner then increases spatial and temporal resolution.

```bash
bash scripts/platforms/mlu/run_magi2_preview_8card.sh
```
