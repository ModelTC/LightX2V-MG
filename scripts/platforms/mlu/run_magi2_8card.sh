#!/bin/bash

set -e

if [[ ${1:-} == --worker ]]; then
  shift
  read -ra cpus <<< "${MAGI2_CPU_LISTS:?}"
  read -ra nodes <<< "${MAGI2_NUMA_NODES:?}"
  exec numactl --physcpubind="${cpus[${LOCAL_RANK:?}]:?missing CPU list}" --interleave="${nodes[LOCAL_RANK]:?missing NUMA nodes}" "$@"
fi

lightx2v_path=${LIGHTX2V_PATH:-$(cd "$(dirname "$0")/../../.." && pwd)}
model_path=${MAGI2_MODEL_PATH:-/path/to/MAGI-2}

export PLATFORM=cambricon_mlu
export MLU_VISIBLE_DEVICES=${MLU_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
source "${lightx2v_path}/scripts/base/base.sh"

mkdir -p "$lightx2v_path/save_results"
worker=(-m lightx2v.infer)
if [[ -n ${MAGI2_CPU_LISTS:-} || -n ${MAGI2_NUMA_NODES:-} ]]; then
  worker=(--no-python bash "$0" --worker python -m lightx2v.infer)
fi
torchrun --standalone --nproc_per_node=8 "${worker[@]}" \
  --model_cls magi2 \
  --task t2av \
  --model_path "$model_path" \
  --config_json "${MAGI2_CONFIG:-$lightx2v_path/configs/platforms/mlu/magi2_8gpu.json}" \
  --prompt "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound." \
  --save_result_path "${MAGI2_OUTPUT:-$lightx2v_path/save_results/output_magi2_t2av_mlu.mp4}" "$@"
