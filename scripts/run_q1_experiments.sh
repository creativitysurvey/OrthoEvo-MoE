#!/usr/bin/env bash
set -euo pipefail

# Reproducible Parallel GPU Execution Pipeline for OrthoEvo-MoE (SCI Q1 Benchmark Suite)
# Supports multi-GPU parallel worker queue (e.g., 2x A800 80GB on node107), local LLaVA JSON
# or HuggingFace Parquet datasets (default: HuggingFaceH4/llava-instruct-mix-vsft), and SMOKE_TEST=1.

export HF_HOME="${HF_HOME:-/data/liwei/hf-cache}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1

DATASET_JSON="${DATASET_JSON:-/data/liwei/datasets/llava_v1_5_mix665k.json}"
IMAGE_ROOT="${IMAGE_ROOT:-/data/liwei/datasets}"
HF_DATASET="${HF_DATASET:-HuggingFaceH4/llava-instruct-mix-vsft}"
HF_SPLIT="${HF_SPLIT:-train}"
HF_CONFIG="${HF_CONFIG:-}"

MODEL_QWEN="${MODEL_QWEN:-Qwen/Qwen2-VL-2B-Instruct}"
MODEL_LLAVA="${MODEL_LLAVA:-llava-hf/llava-1.5-7b-hf}"
EVAL_BACKEND="${EVAL_BACKEND:-lmms_eval}"
EVAL_TASKS="${EVAL_TASKS:-vqav2_val_lite,gqa_lite,textvqa_val_lite,pope,mme,scienceqa_img,mmstar}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"

MAX_SAMPLES="${MAX_SAMPLES:-}"
MAX_STEPS="${MAX_STEPS:-}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
SMOKE_TEST="${SMOKE_TEST:-0}"
SKIP_QWEN="${SKIP_QWEN:-0}"
SKIP_LLAVA="${SKIP_LLAVA:-0}"

BATCH_SIZE_QWEN="${BATCH_SIZE_QWEN:-4}"
GRAD_ACCUM_QWEN="${GRAD_ACCUM_QWEN:-4}"
BATCH_SIZE_LLAVA="${BATCH_SIZE_LLAVA:-4}"
GRAD_ACCUM_LLAVA="${GRAD_ACCUM_LLAVA:-4}"
ALPHA_AUX="${ALPHA_AUX:-0.01}"
LAMBDA_ORTHO="${LAMBDA_ORTHO:-2.0}"

SEEDS_STR="${SEEDS_STR:-42 43 44}"
QWEN_MODES_STR="${QWEN_MODES_STR:-dense_lora static_moe_lora evomoe_lora orthoevo_no_ortho orthoevo_hard_only orthoevo_no_evo orthoevo_full}"
LLAVA_MODES_STR="${LLAVA_MODES_STR:-dense_lora static_moe_lora evomoe_lora orthoevo_full}"

read -r -a SEEDS <<< "${SEEDS_STR}"
read -r -a QWEN_MODES <<< "${QWEN_MODES_STR}"
read -r -a LLAVA_MODES <<< "${LLAVA_MODES_STR}"

if [[ -z "${GPU_IDS:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_IDS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd, - || true)
  fi
  GPU_IDS="${GPU_IDS:-0}"
fi
IFS=',' read -r -a GPU_ARR <<< "${GPU_IDS}"

if [[ -n "${DATASET_JSON}" && -f "${DATASET_JSON}" ]]; then
  DATA_ARGS=(--dataset_path "${DATASET_JSON}" --image_root "${IMAGE_ROOT}")
  DATA_DESC="local:${DATASET_JSON}"
else
  DATA_ARGS=(--hf_dataset "${HF_DATASET}" --hf_split "${HF_SPLIT}")
  if [[ -n "${HF_CONFIG}" ]]; then
    DATA_ARGS+=(--hf_config "${HF_CONFIG}")
  fi
  DATA_DESC="hf:${HF_DATASET}:${HF_SPLIT}"
fi

EXTRA_TRAIN_ARGS=()
EXTRA_EVAL_ARGS=()
LOCAL_FLAG_ARGS=()
if [[ -n "${MAX_SAMPLES}" ]]; then
  EXTRA_TRAIN_ARGS+=(--max_samples "${MAX_SAMPLES}")
fi
if [[ -n "${MAX_STEPS}" ]]; then
  EXTRA_TRAIN_ARGS+=(--max_steps "${MAX_STEPS}")
fi
if [[ -n "${MAX_EVAL_SAMPLES}" ]]; then
  EXTRA_EVAL_ARGS+=(--max_eval_samples "${MAX_EVAL_SAMPLES}")
fi
if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
  EXTRA_TRAIN_ARGS+=(--local_files_only)
  EXTRA_EVAL_ARGS+=(--local_files_only)
  LOCAL_FLAG_ARGS+=(--local_files_only)
fi

mkdir -p logs checkpoints

if [[ "${SMOKE_TEST}" == "1" ]]; then
  SMOKE_GPU="${GPU_ARR[0]}"
  SMOKE_DIR="checkpoints/smoke_test/Qwen2-VL-2B-Instruct/orthoevo_full/seed_42"
  echo "=== [SMOKE TEST] GPU=${SMOKE_GPU} | Data=${DATA_DESC} | Model=${MODEL_QWEN} ==="
  CUDA_VISIBLE_DEVICES="${SMOKE_GPU}" python3 train_mllm_orthoevo.py \
    --model_name_or_path "${MODEL_QWEN}" \
    --output_dir "${SMOKE_DIR}" \
    --ablation_mode orthoevo_full \
    --rank 16 \
    --num_vision_experts 4 \
    --num_text_experts 4 \
    --top_k 2 \
    --alpha_aux "${ALPHA_AUX}" \
    --lambda_ortho "${LAMBDA_ORTHO}" \
    --beta_min 0.70 \
    --beta_max 0.89 \
    --evo_ratio 0.20 \
    --batch_size "${BATCH_SIZE_QWEN}" \
    --grad_accum_steps "${GRAD_ACCUM_QWEN}" \
    --max_samples 256 \
    --max_steps 16 \
    --log_every 4 \
    --seed 42 \
    --bf16 \
    --grad_checkpointing \
    --skip_if_done \
    "${DATA_ARGS[@]}" \
    ${LOCAL_FLAG_ARGS[@]+"${LOCAL_FLAG_ARGS[@]}"}

  CUDA_VISIBLE_DEVICES="${SMOKE_GPU}" python3 eval_and_profile.py \
    --mode gpu_eval \
    --model_name_or_path "${MODEL_QWEN}" \
    --adapter_path "${SMOKE_DIR}/orthoevo_adapter.pt" \
    --eval_backend "${EVAL_BACKEND}" \
    --lmms_model_type qwen2_vl \
    --tasks "${SMOKE_TASKS:-pope}" \
    --num_gpus 1 \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --max_eval_samples "${SMOKE_EVAL_SAMPLES:-32}" \
    --eval_output_dir "${SMOKE_DIR}" \
    --bf16 \
    ${LOCAL_FLAG_ARGS[@]+"${LOCAL_FLAG_ARGS[@]}"}

  python3 - "${SMOKE_DIR}" <<'PY'
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
tm = json.loads((d / "train_metrics.json").read_text())
em = json.loads((d / "eval_metrics.json").read_text())
assert len(tm.get("history", [])) >= 1, "Empty train history"
benchmarks = em.get("benchmarks", {})
print("[SMOKE PASS] train_summary:", tm.get("summary_metrics"))
print("[SMOKE PASS] eval_benchmarks:", benchmarks, "profiling:", em.get("profiling"))
if any(v is None for v in benchmarks.values()):
    raw_keys = {k: list(v.keys()) if isinstance(v, dict) else v for k, v in em.get("raw_results", {}).items()}
    print("[SMOKE INFO] raw_results keys:", raw_keys)
PY
  exit 0
fi

# Sequential pre-fetch prevents concurrent parallel GPU workers from racing on HF downloads
if [[ "${LOCAL_FILES_ONLY}" != "1" ]]; then
  echo "=== Pre-fetching models and dataset index cleanly before launching parallel workers ==="
  PREFETCH_MODELS=()
  if [[ "${SKIP_QWEN}" != "1" ]]; then
    PREFETCH_MODELS+=("${MODEL_QWEN}")
  fi
  if [[ "${SKIP_LLAVA}" != "1" ]]; then
    PREFETCH_MODELS+=("${MODEL_LLAVA}")
  fi
  for PM in ${PREFETCH_MODELS[@]+"${PREFETCH_MODELS[@]}"}; do
    python3 - "${PM}" <<'PY'
import sys
from huggingface_hub import snapshot_download
from transformers import AutoProcessor

repo = sys.argv[1]
print(f"[Pre-fetch] Syncing model snapshot: {repo}")
snapshot_download(repo_id=repo)
AutoProcessor.from_pretrained(repo, trust_remote_code=True)
PY
  done
  if [[ "${DATA_DESC}" == hf:* ]]; then
    python3 - "${HF_DATASET}" "${HF_CONFIG}" "${HF_SPLIT}" <<'PY'
import sys
from datasets import load_dataset

repo, cfg, split = sys.argv[1], sys.argv[2] or None, sys.argv[3]
print(f"[Pre-fetch] Syncing HF dataset: {repo} ({split})")
load_dataset(repo, cfg, split=split)
PY
  fi
fi

QUEUE_FILE="logs/.q1_job_queue.$$"
LOCK_FILE="logs/.q1_job_lock.$$"
FAIL_PREFIX="logs/.q1_job_fail_.$$"
rm -f "${QUEUE_FILE}" "${LOCK_FILE}" "${FAIL_PREFIX}"_*
touch "${QUEUE_FILE}" "${LOCK_FILE}"

enqueue_backbone() {
  local MODEL="$1"
  local BS="$2"
  local ACCUM="$3"
  shift 3
  local MODES=("$@")
  local TAG
  TAG=$(basename "${MODEL}")
  local LOWER_MODEL
  LOWER_MODEL=$(echo "${MODEL}" | tr '[:upper:]' '[:lower:]')
  local LMMS_TYPE="llava_hf"
  if [[ "${LOWER_MODEL}" == *"qwen2"* ]]; then
    LMMS_TYPE="qwen2_vl"
  fi

  local DENSE_DIR="checkpoints/${TAG}/dense_base"
  if [[ ! -f "${DENSE_DIR}/eval_metrics.json" ]]; then
    echo "eval_base|${MODEL}|${TAG}|${LMMS_TYPE}|${DENSE_DIR}" >> "${QUEUE_FILE}"
  fi

  for MODE in "${MODES[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      local OUT_DIR="checkpoints/${TAG}/${MODE}/seed_${SEED}"
      if [[ ! -f "${OUT_DIR}/orthoevo_adapter.pt" || ! -f "${OUT_DIR}/train_metrics.json" || ! -f "${OUT_DIR}/eval_metrics.json" ]]; then
        echo "train_eval|${MODEL}|${TAG}|${LMMS_TYPE}|${MODE}|${SEED}|${OUT_DIR}|${BS}|${ACCUM}" >> "${QUEUE_FILE}"
      fi
    done
  done
}

if [[ "${SKIP_QWEN}" != "1" ]]; then
  enqueue_backbone "${MODEL_QWEN}" "${BATCH_SIZE_QWEN}" "${GRAD_ACCUM_QWEN}" "${QWEN_MODES[@]}"
fi
if [[ "${SKIP_LLAVA}" != "1" ]]; then
  enqueue_backbone "${MODEL_LLAVA}" "${BATCH_SIZE_LLAVA}" "${GRAD_ACCUM_LLAVA}" "${LLAVA_MODES[@]}"
fi

TOTAL_JOBS=$(wc -l < "${QUEUE_FILE}" | tr -d ' ')
echo "=== Dispatching ${TOTAL_JOBS} pending jobs across ${#GPU_ARR[@]} GPU(s): [${GPU_IDS}] | Data=${DATA_DESC} ==="

run_single_job() {
  local GPU_ID="$1"
  local JOB_LINE="$2"
  local FAIL_LOG="${FAIL_PREFIX}_${GPU_ID}"
  IFS='|' read -r JTYPE J1 J2 J3 J4 J5 J6 J7 J8 <<< "${JOB_LINE}"

  if [[ "${JTYPE}" == "eval_base" ]]; then
    local MODEL="${J1}" TAG="${J2}" LMMS_TYPE="${J3}" DENSE_DIR="${J4}"
    local LOG_FILE="logs/${TAG}_dense_base.log"
    echo "[GPU ${GPU_ID}] Starting dense base eval: ${TAG} -> ${LOG_FILE}"
    if CUDA_VISIBLE_DEVICES="${GPU_ID}" python3 eval_and_profile.py \
        --mode gpu_eval \
        --model_name_or_path "${MODEL}" \
        --adapter_path none \
        --eval_backend "${EVAL_BACKEND}" \
        --lmms_model_type "${LMMS_TYPE}" \
        --tasks "${EVAL_TASKS}" \
        --num_gpus 1 \
        --eval_batch_size "${EVAL_BATCH_SIZE}" \
        --eval_output_dir "${DENSE_DIR}" \
        --bf16 ${EXTRA_EVAL_ARGS[@]+"${EXTRA_EVAL_ARGS[@]}"} > "${LOG_FILE}" 2>&1; then
      echo "[GPU ${GPU_ID}] Finished dense base eval: ${TAG}"
    else
      echo "[GPU ${GPU_ID}] FAILED dense base eval: ${TAG} (see ${LOG_FILE})"
      echo "${JOB_LINE}" >> "${FAIL_LOG}"
      return 1
    fi
  elif [[ "${JTYPE}" == "train_eval" ]]; then
    local MODEL="${J1}" TAG="${J2}" LMMS_TYPE="${J3}" MODE="${J4}" SEED="${J5}" OUT_DIR="${J6}" BS="${J7}" ACCUM="${J8}"
    local LOG_FILE="logs/${TAG}_${MODE}_seed${SEED}.log"
    echo "[GPU ${GPU_ID}] Starting train+eval: ${TAG} | mode=${MODE} | seed=${SEED} -> ${LOG_FILE}"
    echo "=== Training ${TAG} | mode=${MODE} | seed=${SEED} | GPU=${GPU_ID} ===" > "${LOG_FILE}"
    if ! CUDA_VISIBLE_DEVICES="${GPU_ID}" python3 train_mllm_orthoevo.py \
        --model_name_or_path "${MODEL}" \
        --output_dir "${OUT_DIR}" \
        --ablation_mode "${MODE}" \
        --rank 16 \
        --num_vision_experts 4 \
        --num_text_experts 4 \
        --top_k 2 \
        --alpha_aux "${ALPHA_AUX}" \
        --lambda_ortho "${LAMBDA_ORTHO}" \
        --beta_min 0.70 \
        --beta_max 0.89 \
        --evo_ratio 0.20 \
        --batch_size "${BS}" \
        --grad_accum_steps "${ACCUM}" \
        --seed "${SEED}" \
        --bf16 \
        --grad_checkpointing \
        --skip_if_done \
        "${DATA_ARGS[@]}" \
        ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"} >> "${LOG_FILE}" 2>&1; then
      echo "[GPU ${GPU_ID}] FAILED train: ${TAG} | mode=${MODE} | seed=${SEED} (see ${LOG_FILE})"
      echo "${JOB_LINE}" >> "${FAIL_LOG}"
      return 1
    fi

    if [[ ! -f "${OUT_DIR}/orthoevo_adapter.pt" ]]; then
      echo "[GPU ${GPU_ID}] FAILED train (missing adapter checkpoint): ${TAG} | mode=${MODE} | seed=${SEED} (see ${LOG_FILE})"
      echo "${JOB_LINE}" >> "${FAIL_LOG}"
      return 1
    fi

    if [[ ! -f "${OUT_DIR}/eval_metrics.json" ]]; then
      echo "=== Evaluating ${TAG} | mode=${MODE} | seed=${SEED} | GPU=${GPU_ID} ===" >> "${LOG_FILE}"
      if ! CUDA_VISIBLE_DEVICES="${GPU_ID}" python3 eval_and_profile.py \
          --mode gpu_eval \
          --model_name_or_path "${MODEL}" \
          --adapter_path "${OUT_DIR}/orthoevo_adapter.pt" \
          --eval_backend "${EVAL_BACKEND}" \
          --lmms_model_type "${LMMS_TYPE}" \
          --tasks "${EVAL_TASKS}" \
          --num_gpus 1 \
          --eval_batch_size "${EVAL_BATCH_SIZE}" \
          --eval_output_dir "${OUT_DIR}" \
          --bf16 ${EXTRA_EVAL_ARGS[@]+"${EXTRA_EVAL_ARGS[@]}"} >> "${LOG_FILE}" 2>&1; then
        echo "[GPU ${GPU_ID}] FAILED eval: ${TAG} | mode=${MODE} | seed=${SEED} (see ${LOG_FILE})"
        echo "${JOB_LINE}" >> "${FAIL_LOG}"
        return 1
      fi
    fi
    echo "[GPU ${GPU_ID}] Finished train+eval: ${TAG} | mode=${MODE} | seed=${SEED}"
  fi
}

worker_loop() {
  local GPU_ID="$1"
  local FD
  while true; do
    local JOB_LINE=""
    exec {FD}<>"${LOCK_FILE}"
    flock "${FD}"
    if [[ -s "${QUEUE_FILE}" ]]; then
      JOB_LINE=$(head -n 1 "${QUEUE_FILE}")
      tail -n +2 "${QUEUE_FILE}" > "${QUEUE_FILE}.tmp" && mv "${QUEUE_FILE}.tmp" "${QUEUE_FILE}"
    fi
    flock -u "${FD}"
    exec {FD}>&-

    if [[ -z "${JOB_LINE}" ]]; then
      break
    fi
    run_single_job "${GPU_ID}" "${JOB_LINE}" || true
  done
}

if [[ "${TOTAL_JOBS}" -gt 0 ]]; then
  PIDS=()
  for GPU_ID in "${GPU_ARR[@]}"; do
    worker_loop "${GPU_ID}" &
    PIDS+=("$!")
  done
  for PID in "${PIDS[@]}"; do
    wait "${PID}"
  done
fi

FAIL_COUNT=0
for ff in "${FAIL_PREFIX}"_*; do
  if [[ -f "${ff}" ]]; then
    CNT=$(wc -l < "${ff}" | tr -d ' ')
    FAIL_COUNT=$((FAIL_COUNT + CNT))
  fi
done
rm -f "${QUEUE_FILE}" "${LOCK_FILE}" "${QUEUE_FILE}.tmp"

if [[ "${FAIL_COUNT}" -gt 0 ]]; then
  echo "=== WARNING: ${FAIL_COUNT} job(s) failed (details in ${FAIL_PREFIX}_* and logs/). Fix/re-run script to resume automatically. ==="
else
  rm -f "${FAIL_PREFIX}"_*
fi

echo "=== Aggregating Multi-Seed Results & Regenerating LaTeX Macros ==="
python3 eval_and_profile.py --mode analytical
python3 scripts/aggregate_mllm_results.py --checkpoints_dir checkpoints --output_json results/mllm_benchmarks.json
python3 scripts/sync_results_to_tex.py

if command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  echo "=== Recompiling IEEE Transactions Manuscript ==="
  pdflatex -interaction=nonstopmode final.tex || echo "[Warn] pdflatex pass 1 exited non-zero"
  bibtex final || echo "[Warn] bibtex exited non-zero"
  pdflatex -interaction=nonstopmode final.tex || echo "[Warn] pdflatex pass 2 exited non-zero"
  pdflatex -interaction=nonstopmode final.tex || echo "[Warn] pdflatex pass 3 exited non-zero"
  rm -f final.aux final.bbl final.blg final.log final.out
else
  echo "[Info] pdflatex/bibtex not installed on this node; skipping PDF compilation."
fi

if [[ "${FAIL_COUNT}" -gt 0 ]]; then
  exit 1
fi
