#!/usr/bin/env bash
set -euo pipefail

# Reproducible GPU Execution Pipeline for OrthoEvo-MoE (SCI Q1 Benchmark Suite)
# Requires: 1-4x A800/4090 GPUs, transformers, accelerate, lmms-eval (or native fallback), and LLaVA-Instruct data.

DATASET_JSON="${DATASET_JSON:-/data/liwei/datasets/llava_v1_5_mix665k.json}"
IMAGE_ROOT="${IMAGE_ROOT:-/data/liwei/datasets}"
MODEL_QWEN="${MODEL_QWEN:-Qwen/Qwen2-VL-2B-Instruct}"
MODEL_LLAVA="${MODEL_LLAVA:-llava-hf/llava-1.5-7b-hf}"
EVAL_BACKEND="${EVAL_BACKEND:-lmms_eval}"
EVAL_TASKS="${EVAL_TASKS:-vqav2_val,gqa,textvqa_val,pope,mme,mmbench_en_dev,mmstar}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)}"

SEEDS=(42 43 44)
BACKBONES=("${MODEL_QWEN}" "${MODEL_LLAVA}")
MODES=("dense_lora" "static_moe_lora" "evomoe_lora" "orthoevo_no_ortho" "orthoevo_hard_only" "orthoevo_no_evo" "orthoevo_full")

EXTRA_TRAIN_ARGS=()
EXTRA_EVAL_ARGS=()
if [[ -n "${MAX_SAMPLES}" ]]; then
  EXTRA_TRAIN_ARGS+=(--max_samples "${MAX_SAMPLES}")
fi
if [[ -n "${MAX_EVAL_SAMPLES}" ]]; then
  EXTRA_EVAL_ARGS+=(--max_eval_samples "${MAX_EVAL_SAMPLES}")
fi
if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
  EXTRA_TRAIN_ARGS+=(--local_files_only)
  EXTRA_EVAL_ARGS+=(--local_files_only)
fi

for MODEL in "${BACKBONES[@]}"; do
  TAG=$(basename "$MODEL")
  LOWER_MODEL=$(echo "${MODEL}" | tr '[:upper:]' '[:lower:]')
  if [[ "${LOWER_MODEL}" == *"qwen2"* ]]; then
    LMMS_TYPE="qwen2_vl"
  else
    LMMS_TYPE="llava"
  fi

  # Zero-shot / Dense baseline evaluation
  DENSE_DIR="checkpoints/${TAG}/dense_base"
  if [[ ! -f "${DENSE_DIR}/eval_metrics.json" ]]; then
    echo "=== Evaluating Dense Base: ${TAG} ==="
    python3 eval_and_profile.py \
      --mode gpu_eval \
      --model_name_or_path "${MODEL}" \
      --adapter_path none \
      --eval_backend "${EVAL_BACKEND}" \
      --lmms_model_type "${LMMS_TYPE}" \
      --tasks "${EVAL_TASKS}" \
      --num_gpus "${NUM_GPUS}" \
      --eval_output_dir "${DENSE_DIR}" \
      --bf16 "${EXTRA_EVAL_ARGS[@]}"
  fi

  for MODE in "${MODES[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      OUT_DIR="checkpoints/${TAG}/${MODE}/seed_${SEED}"
      echo "=== Training ${TAG} | mode=${MODE} | seed=${SEED} ==="
      python3 train_mllm_orthoevo.py \
        --model_name_or_path "${MODEL}" \
        --dataset_path "${DATASET_JSON}" \
        --image_root "${IMAGE_ROOT}" \
        --output_dir "${OUT_DIR}" \
        --ablation_mode "${MODE}" \
        --rank 16 \
        --num_vision_experts 4 \
        --num_text_experts 4 \
        --top_k 2 \
        --alpha_aux 0.01 \
        --lambda_ortho 0.05 \
        --beta_min 0.70 \
        --beta_max 0.89 \
        --evo_ratio 0.20 \
        --seed "${SEED}" \
        --bf16 \
        --grad_checkpointing \
        --skip_if_done \
        "${EXTRA_TRAIN_ARGS[@]}"

      if [[ ! -f "${OUT_DIR}/eval_metrics.json" ]]; then
        echo "=== Evaluating ${TAG} | mode=${MODE} | seed=${SEED} ==="
        python3 eval_and_profile.py \
          --mode gpu_eval \
          --model_name_or_path "${MODEL}" \
          --adapter_path "${OUT_DIR}/orthoevo_adapter.pt" \
          --eval_backend "${EVAL_BACKEND}" \
          --lmms_model_type "${LMMS_TYPE}" \
          --tasks "${EVAL_TASKS}" \
          --num_gpus "${NUM_GPUS}" \
          --eval_output_dir "${OUT_DIR}" \
          --bf16 "${EXTRA_EVAL_ARGS[@]}"
      fi
    done
  done
done

echo "=== Aggregating Multi-Seed Results & Regenerating LaTeX Macros ==="
python3 eval_and_profile.py --mode analytical
python3 scripts/aggregate_mllm_results.py --checkpoints_dir checkpoints --output_json results/mllm_benchmarks.json
python3 scripts/sync_results_to_tex.py

echo "=== Recompiling IEEE Transactions Manuscript ==="
pdflatex -interaction=nonstopmode final.tex
bibtex final
pdflatex -interaction=nonstopmode final.tex
pdflatex -interaction=nonstopmode final.tex
rm -f final.aux final.bbl final.blg final.log final.out
