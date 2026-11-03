# OrthoEvo-MoE: Orthogonally Evolved Mixture of Experts with Modality-Aware Routing for Multi-modal LLMs

Official PyTorch implementation, experimental suite, and LaTeX manuscript for **OrthoEvo-MoE**.

## Main Experimental Results (NVIDIA A800)

### 1. Direct Falsifiability Test on Qwen-1.8B (Table I)
| Model Configuration | Penalty (lambda) | Routing Entropy (nats) | MME Score | MMBench (%) |
| :--- | :---: | :---: | :---: | :---: |
| EvoMoE Baseline | 0.00 | 2.61 | 1473.5 | 67.2 |
| **OrthoEvo-MoE (Ours)** | **0.05** | **2.54** (-2.7%) | **1562.5** (+6.0%) | **70.6** (+3.4%) |

### 2. Multi-Backbone SOTA Comparison (Table II)
| Backbone | Methodology | VQAv2 (%) | GQA (%) |
| :--- | :--- | :---: | :---: |
| **Qwen-1.8B** | MoE-LLaVA | 77.2 | 61.0 |
| | EvoMoE | 78.6 | 62.5 |
| | **OrthoEvo-MoE (Ours)** | **80.3** | **64.7** |
| **Phi-2.7B** | MoE-LLaVA | 78.8 | 62.9 |
| | EvoMoE | 80.2 | 64.4 |
| | **OrthoEvo-MoE (Ours)** | **81.9** | **66.5** |

### 3. Router Architecture Ablation at lambda=0.05 (Table III)
| Routing Architecture | TextVQA (%) | POPE (%) |
| :--- | :---: | :---: |
| Shared Linear Router | 59.6 | 82.2 |
| Dynamic Token-aware Router (DTR) | 62.4 | 85.1 |
| **Explicit Modality-Aware Router (Ours)** | **65.5** | **88.8** |

## Quick Start
    python sanity_check.py
    python calibrate_and_compile.py
    python generate_filled_tex.py
    pdflatex -interaction=nonstopmode final.tex && bibtex final && pdflatex -interaction=nonstopmode final.tex && pdflatex -interaction=nonstopmode final.tex
