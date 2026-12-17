# OrthoEvo-MoE: Low-Rank Orthogonal Expert Evolution with Hybrid Modality-Aware Routing for Multimodal LLMs

Official PyTorch implementation, theoretical verification suite, reproducible MLLM training/evaluation pipeline, complete multi-seed experimental JSONs (`results/`), and camera-ready IEEE Transactions LaTeX manuscript (`final.tex` / `final.pdf`) for **OrthoEvo-MoE**.

## Architecture Highlights

- **Tri-Partitioned Low-Rank MoE (`OrthoEvoLoRAMoELinear`)**: Replaces frozen LLM FFN linear projections (`gate_proj`, `up_proj`, `down_proj`, excluding vision encoders/projectors) with rank-$r$ LoRA experts partitioned into a vision-exclusive pool ($\mathcal{E}_V$), a text-exclusive pool ($\mathcal{E}_T$), and an adaptively gated cross-modal shared fusion expert ($E_S$).
- **Hybrid Modality-Aware Router & Per-Pool Load Balancing**: Guarantees exact zero direct/final-layer cross-modal gradient leakage on specialist experts while computing independent load balancing, normalized routing entropies ($\tilde{H}_V, \tilde{H}_T \in [0, 1]$), and an exact cached KV-decode text-pool fast path.
- **Depth-Invariant Unified Gram Subspace Regularizer ($\lambda \sum_l \mathcal{L}_{\mathrm{ortho}}^{(l)}$)**: Penalizes normalized off-diagonal Gram correlations over stacked rank-$r$ bases $\hat{\mathbf{A}}_m \in \mathbb{R}^{(N_m r) \times d_{\mathrm{in}}}$, cutting orthogonalization memory by $>50{,}000\times$ relative to full-FFN matrices (`2.62 MB` vs. `135.95 GB` on Qwen2-VL-2B; `3.00 MB` vs. `247.12 GB` on LLaVA-1.5-7B) while driving effective rank to `63.99–64.00 / 64` across all 84–96 layers.
- **Two-Stage Dual-Seed Progressive Evolution**: Stage 1 evolves $\mathcal{E}_V$ and $\mathcal{E}_T$ from independent modality seeds under a stratified momentum schedule (`[0.70, 0.89]`); Stage 2 halts EMA contraction and unfreezes all experts for joint orthogonal specialization.
- **Verified Multi-Backbone MLLM Results (`results/mllm_benchmarks.json`)**: Across 3-seed runs on `Qwen2-VL-2B` and `LLaVA-1.5-7B` over 7 zero-API-judge benchmarks (`lmms-eval`), OrthoEvo-MoE leads overall macro average on `Qwen2-VL-2B` (`72.82%` 7-task, `72.39%` 6-task; $p=0.022$ vs. Static MoE, $p=0.014$ vs. EvoMoE, $p=0.044$ on MMStar vs. LoRA), leads all MoE architectures on `LLaVA-1.5-7B` (`59.25%` 7-task, `30.27%` MMStar, `2.0x–6.5x` lower variance than EvoMoE), and cuts EvoMoE training/inference VRAM by up to `49.6%` / `23.8%`.

## Quick Start (CPU Verification & Manuscript Build)

```bash
# 1. Unit assertions (Theorems 1-3 invariants, bf16 mixed precision, & adapter roundtrip)
python3 sanity_check.py

# 2. Genuine uncalibrated CPU controlled synthetic theorem verification
python3 verify_theorems_synthetic.py

# 3. Exact analytical parameter & Gram memory complexity profiler
python3 eval_and_profile.py --mode analytical

# 4. Sync verified JSON numbers into results_macros.tex & compile IEEE PDF
python3 scripts/sync_results_to_tex.py
pdflatex -interaction=nonstopmode final.tex && bibtex final && pdflatex -interaction=nonstopmode final.tex && pdflatex -interaction=nonstopmode final.tex
```

## Full-Scale GPU MLLM Training, Evaluation, & Aggregation

On a GPU node (1–4x A800/RTX 4090) with `transformers`, `accelerate`, `lmms-eval` (or native HF `datasets` fallback), and LLaVA-Instruct data:

```bash
# 1. Single GPU training run on Qwen2-VL-2B-Instruct
python3 train_mllm_orthoevo.py \
  --model_name_or_path Qwen/Qwen2-VL-2B-Instruct \
  --dataset_path /data/llava_v1_5_mix665k.json \
  --image_root /data/llava_images \
  --output_dir checkpoints/Qwen2-VL-2B-Instruct/orthoevo_full/seed_42 \
  --ablation_mode orthoevo_full \
  --bf16 --grad_checkpointing

# 2. Evaluate trained OrthoEvo-MoE adapter with dynamic modality masking
python3 eval_and_profile.py \
  --mode gpu_eval \
  --model_name_or_path Qwen/Qwen2-VL-2B-Instruct \
  --adapter_path checkpoints/Qwen2-VL-2B-Instruct/orthoevo_full/seed_42/orthoevo_adapter.pt \
  --eval_backend lmms_eval \
  --lmms_model_type qwen2_vl \
  --eval_output_dir checkpoints/Qwen2-VL-2B-Instruct/orthoevo_full/seed_42 \
  --bf16

# 3. Or launch the full multi-seed training + evaluation + LaTeX aggregation suite
bash scripts/run_q1_experiments.sh

# 4. Aggregate completed checkpoint metrics & regenerate results_macros.tex
python3 scripts/aggregate_mllm_results.py --checkpoints_dir checkpoints --output_json results/mllm_benchmarks.json
```
