#!/bin/bash
set -e

export PLATFORM=metax_cuda
export MACA_VISIBLE_DEVICES=${MACA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
if [[ ${1:-} == --worker ]]; then
  shift
  # Set visibility before Python or MACA initializes the pinned host allocator.
  IFS=, read -ra devices <<< "${MACA_VISIBLE_DEVICES// /}"
  export MACA_VISIBLE_DEVICES=${devices[${LOCAL_RANK:?}]:?missing device for LOCAL_RANK}
  export CUDA_VISIBLE_DEVICES=$MACA_VISIBLE_DEVICES
  exec "$@"
fi

lightx2v_path=${LIGHTX2V_PATH:-$(cd "$(dirname "$0")/../../.." && pwd)}
model_path=${MAGI2_MODEL_PATH:-/path/to/MAGI-2}

source "$lightx2v_path/scripts/base/base.sh"

mkdir -p "$lightx2v_path/save_results"
worker=(-m lightx2v.infer)
if [[ ${MAGI2_SINGLE_DEVICE:-1} == 1 ]]; then
  worker=(--no-python bash "$0" --worker python -m lightx2v.infer)
fi
torchrun --standalone --nproc_per_node=8 "${worker[@]}" \
  --model_cls magi2 --task t2av \
  --model_path "$model_path" \
  --config_json "${MAGI2_CONFIG:-$lightx2v_path/configs/platforms/metax/magi2_8gpu_mx4.json}" \
  --prompt "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound." \
  --save_result_path "${MAGI2_OUTPUT:-$lightx2v_path/save_results/output_magi2_t2av_metax.mp4}" "$@"
