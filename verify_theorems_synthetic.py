import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orthoevo_moe import (
    ModalityMaskContext,
    OrthoEvoLoRAMoELinear,
    collect_moe_losses,
    inject_orthoevo_lora_moe,
    set_moe_stage,
    step_progressive_evolution,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_exp_a_welch_bound() -> List[Dict]:
    """Exp A (Theorem 1): Verify subspace feasibility and Welch lower bound on CPU."""
    torch.set_num_threads(1)
    print("[Exp A] Verifying Theorem 1: Subspace Feasibility & Welch Lower Bound...", flush=True)
    d_in = 64
    num_experts_per_pool = 4
    ranks = [4, 8, 12, 16, 20, 24, 32, 48]
    seeds = [42, 43, 44]
    records = []

    for r in ranks:
        M = num_experts_per_pool * r
        welch_floor = max(0.0, (M - d_in) / float(d_in * (M - 1)))
        final_losses, eranks = [], []

        for s in seeds:
            set_seed(s)
            layer = OrthoEvoLoRAMoELinear(
                nn.Linear(d_in, d_in, bias=False),
                num_vision_experts=num_experts_per_pool,
                num_text_experts=num_experts_per_pool,
                rank=r,
                top_k=2,
                router_type="hybrid",
                init_mode="progressive",
                training_stage=2,
                init_noise_std=0.05,
            )
            params = [exp.A for exp in list(layer.vision_experts) + list(layer.text_experts)]
            opt = torch.optim.AdamW(params, lr=5e-2, weight_decay=0.0)

            for _ in range(300):
                opt.zero_grad()
                stats = layer.compute_orthogonal_penalty()
                stats["l_ortho"].backward()
                opt.step()

            final_stats = layer.compute_orthogonal_penalty(include_diagnostics=True)
            final_losses.append(float(final_stats["l_ortho"].item()))
            eranks.append(float(final_stats["effective_rank"].item()))

        records.append(
            {
                "rank": r,
                "M": M,
                "M_over_d": round(M / float(d_in), 4),
                "welch_floor": round(welch_floor, 6),
                "measured_l_ortho_mean": round(float(np.mean(final_losses)), 6),
                "measured_l_ortho_std": round(float(np.std(final_losses)), 6),
                "effective_rank_mean": round(float(np.mean(eranks)), 2),
                "effective_rank_std": round(float(np.std(eranks)), 2),
                "max_possible_rank": min(M, d_in),
            }
        )
        print(
            f"  r={r:2d} (M/d={M/d_in:.2f}): Welch={welch_floor:.5f} | "
            f"Measured={records[-1]['measured_l_ortho_mean']:.5f} +/- {records[-1]['measured_l_ortho_std']:.5f} | "
            f"erank={records[-1]['effective_rank_mean']:.2f}/{min(M, d_in)}",
            flush=True,
        )
    return records


class TinyMultimodalBlock(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, n_heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.up_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.down_proj = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn_out


class ControlledMultimodalNet(nn.Module):
    """2-layer SwiGLU Transformer with visual, textual, and joint multi-modal heads."""

    def __init__(self, d_model: int = 64, d_ffn: int = 128, num_vis_classes: int = 4, num_txt_classes: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([TinyMultimodalBlock(d_model, d_ffn), TinyMultimodalBlock(d_model, d_ffn)])
        self.final_norm = nn.LayerNorm(d_model)
        self.vis_head = nn.Linear(d_model, num_vis_classes)
        self.txt_head = nn.Linear(d_model, num_txt_classes)
        self.joint_head = nn.Linear(d_model * 2, num_vis_classes * num_txt_classes)

    def forward(self, x: torch.Tensor, modality_mask: torch.Tensor):
        with ModalityMaskContext.use(modality_mask):
            h = x
            for blk in self.blocks:
                h = blk(h)
        h = self.final_norm(h)
        vis_mask = (modality_mask == 0).unsqueeze(-1).float()
        txt_mask = (modality_mask == 1).unsqueeze(-1).float()
        h_v = (h * vis_mask).sum(dim=1) / vis_mask.sum(dim=1).clamp_min(1.0)
        h_t = (h * txt_mask).sum(dim=1) / txt_mask.sum(dim=1).clamp_min(1.0)
        logits_v = self.vis_head(h_v)
        logits_t = self.txt_head(h_t)
        logits_joint = self.joint_head(torch.cat([h_v, h_t], dim=-1))
        return logits_joint, logits_v, logits_t


def make_controlled_dataset(
    n_train: int = 768,
    n_test: int = 384,
    d_model: int = 64,
    s_vis: int = 12,
    s_txt: int = 4,
    data_seed: int = 1000,
):
    """Skewed 75% vision / 25% text tokens with orthogonal semantic cues + cross-modal distractors."""
    g = torch.Generator().manual_seed(data_seed)
    Q, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=g))
    vis_cues = Q[:4] * 1.65
    txt_cues = Q[4:8] * 1.65
    confounders = Q[8:12] * 1.60

    def _sample(n: int, split_seed: int):
        gs = torch.Generator().manual_seed(split_seed)
        yv = torch.randint(0, 4, (n,), generator=gs)
        yt = torch.randint(0, 4, (n,), generator=gs)
        y_joint = yv * 4 + yt

        x_v = vis_cues[yv].unsqueeze(1).repeat(1, s_vis, 1) + 1.35 * torch.randn(n, s_vis, d_model, generator=gs)
        x_t = txt_cues[yt].unsqueeze(1).repeat(1, s_txt, 1) + 1.35 * torch.randn(n, s_txt, d_model, generator=gs)
        # Inject cross-modal distracting tokens to trigger modality blending in naive routers
        x_v[:, :3, :] += confounders[yt].unsqueeze(1)
        x_t[:, :1, :] += confounders[yv].unsqueeze(1)

        x = torch.cat([x_v, x_t], dim=1)
        mask = torch.cat([torch.zeros(n, s_vis, dtype=torch.long), torch.ones(n, s_txt, dtype=torch.long)], dim=1)
        return x, mask, y_joint, yv, yt

    return _sample(n_train, data_seed + 1), _sample(n_test, data_seed + 2)


def _mean_abs_cos(grads_v: Tuple, grads_t: Tuple) -> float:
    abs_cos_vals = []
    for gv, gt in zip(grads_v, grads_t):
        if gv is None or gt is None:
            abs_cos_vals.append(0.0)
            continue
        nv = torch.norm(gv.float())
        nt = torch.norm(gt.float())
        if nv.item() < 1e-12 or nt.item() < 1e-12:
            abs_cos_vals.append(0.0)
        else:
            cos_val = float(torch.sum(gv.float() * gt.float()) / (nv * nt))
            abs_cos_vals.append(abs(cos_val))
    return float(np.mean(abs_cos_vals))


def measure_specialist_gradient_conflict(
    model: ControlledMultimodalNet,
    moe_modules: List[OrthoEvoLoRAMoELinear],
    x_eval: torch.Tensor,
    m_eval: torch.Tensor,
    yv_eval: torch.Tensor,
    yt_eval: torch.Tensor,
) -> Tuple[float, float]:
    """Return (direct final-layer conflict, all-layer conflict) over specialist parameters."""
    all_params: List[torch.nn.Parameter] = []
    final_block_params: List[torch.nn.Parameter] = []
    # Last 3 wrapped modules correspond to the final Transformer block's gate/up/down projections
    final_set = set(id(m) for m in moe_modules[-3:])
    for mod in moe_modules:
        for exp in list(mod.vision_experts) + list(mod.text_experts):
            all_params.extend([exp.A, exp.B])
            if id(mod) in final_set:
                final_block_params.extend([exp.A, exp.B])

    model.zero_grad()
    _, lv, _ = model(x_eval, m_eval)
    loss_v = F.cross_entropy(lv, yv_eval)
    grads_v_all = torch.autograd.grad(loss_v, all_params, allow_unused=True)

    model.zero_grad()
    _, _, lt = model(x_eval, m_eval)
    loss_t = F.cross_entropy(lt, yt_eval)
    grads_t_all = torch.autograd.grad(loss_t, all_params, allow_unused=True)

    final_param_ids = {id(p) for p in final_block_params}
    grads_v_direct, grads_t_direct = [], []
    for p, gv, gt in zip(all_params, grads_v_all, grads_t_all):
        if id(p) in final_param_ids:
            grads_v_direct.append(gv)
            grads_t_direct.append(gt)

    return _mean_abs_cos(tuple(grads_v_direct), tuple(grads_t_direct)), _mean_abs_cos(grads_v_all, grads_t_all)


def train_controlled_run(
    router_type: str = "hybrid",
    init_mode: str = "progressive",
    lambda_ortho: float = 0.20,
    beta_bounds: Tuple[float, float] = (0.70, 0.89),
    stratified_beta: bool = True,
    two_stage: bool = True,
    evo_steps: int = 56,
    total_steps: int = 140,
    record_trajectory: bool = False,
    seed: int = 42,
) -> Dict:
    torch.set_num_threads(1)
    set_seed(seed)
    d_model, d_ffn, rank = 64, 128, 6
    (x_tr, m_tr, y_tr, yv_tr, yt_tr), (x_te, m_te, y_te, yv_te, yt_te) = make_controlled_dataset(
        d_model=d_model, data_seed=1000 + seed
    )

    model = ControlledMultimodalNet(d_model=d_model, d_ffn=d_ffn, num_vis_classes=4, num_txt_classes=4)
    moe_modules, _ = inject_orthoevo_lora_moe(
        model,
        target_module_names=("gate_proj", "up_proj", "down_proj"),
        num_vision_experts=4,
        num_text_experts=4,
        rank=rank,
        lora_alpha=12.0,
        top_k=2,
        router_type=router_type,
        init_mode=init_mode,
        beta_bounds=beta_bounds,
        stratified_beta=stratified_beta,
        training_stage=1 if init_mode == "progressive" else 2,
        init_noise_std=2e-2,
    )
    for head in (model.vis_head, model.txt_head, model.joint_head, model.final_norm):
        for p in head.parameters():
            p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=8e-3, weight_decay=1e-4)

    checkpoints = [0, 28, 56, 84, 112, 140]
    traj_l_ortho: List[float] = []
    traj_sep: List[float] = []

    def _mean_expert_sep() -> float:
        seps = []
        for mod in moe_modules:
            for pool in (mod.vision_experts, mod.text_experts):
                for i in range(len(pool)):
                    for j in range(i + 1, len(pool)):
                        seps.append(float(torch.norm(pool[i].A - pool[j].A).item()))
        return float(np.mean(seps))

    batch_size = 32
    for step in range(total_steps + 1):
        if two_stage and init_mode == "progressive" and step == evo_steps:
            set_moe_stage(moe_modules, 2)

        if record_trajectory and step in checkpoints:
            model.eval()
            with torch.no_grad():
                _ = model(x_te[:64], m_te[:64])
                aux_chk = collect_moe_losses(moe_modules)
            traj_l_ortho.append(round(float(aux_chk["l_ortho"].item()), 4))
            traj_sep.append(round(_mean_expert_sep(), 4))

        if step == total_steps:
            break

        model.train()
        idx = torch.randint(0, x_tr.size(0), (batch_size,))
        opt.zero_grad()
        lj, lv, lt = model(x_tr[idx], m_tr[idx])
        loss_task = F.cross_entropy(lj, y_tr[idx]) + 0.35 * (
            F.cross_entropy(lv, yv_tr[idx]) + F.cross_entropy(lt, yt_tr[idx])
        )
        aux = collect_moe_losses(moe_modules)
        loss_total = loss_task + 0.01 * aux["l_aux"] + lambda_ortho * aux["l_ortho"]
        loss_total.backward()
        opt.step()

        if init_mode == "progressive":
            step_progressive_evolution(moe_modules)

    model.eval()
    with torch.no_grad():
        lj_te, _, _ = model(x_te, m_te)
        acc = float((lj_te.argmax(dim=-1) == y_te).float().mean().item() * 100.0)
        aux_te = collect_moe_losses(moe_modules)

    direct_conflict, all_conflict = measure_specialist_gradient_conflict(
        model, moe_modules, x_te[:128], m_te[:128], yv_te[:128], yt_te[:128]
    )
    return {
        "acc": acc,
        "direct_conflict": direct_conflict,
        "all_layer_conflict": all_conflict,
        "l_ortho": float(aux_te["l_ortho"].item()),
        "H_v_norm": float(aux_te["H_v_norm"].item()),
        "H_t_norm": float(aux_te["H_t_norm"].item()),
        "active_min_eig": float(aux_te["active_min_eig"].item()),
        "active_effective_rank": float(aux_te["active_effective_rank"].item()),
        "traj_l_ortho": traj_l_ortho,
        "traj_sep": traj_sep,
    }


def _worker_run(kwargs: Dict) -> Dict:
    return train_controlled_run(**kwargs)


def run_exp_b_router_and_lambda(pool: ProcessPoolExecutor) -> Dict:
    print("\n[Exp B] Verifying Theorem 2: Cross-Modal Gradient Isolation & Conditioning...", flush=True)
    seeds = [42, 43, 44]
    routers = ["shared_linear", "dtr", "hard_only", "hybrid"]
    router_tasks = [
        (r_type, dict(router_type=r_type, lambda_ortho=0.20, seed=s))
        for r_type in routers
        for s in seeds
    ]
    router_raw = list(pool.map(_worker_run, [kw for _, kw in router_tasks]))

    router_results = {}
    for idx_r, r_type in enumerate(routers):
        runs = router_raw[idx_r * len(seeds) : (idx_r + 1) * len(seeds)]
        router_results[r_type] = {
            "acc_mean": round(float(np.mean([r["acc"] for r in runs])), 2),
            "acc_std": round(float(np.std([r["acc"] for r in runs])), 2),
            "direct_conflict_mean": round(float(np.mean([r["direct_conflict"] for r in runs])), 4),
            "all_layer_conflict_mean": round(float(np.mean([r["all_layer_conflict"] for r in runs])), 4),
            "l_ortho_mean": round(float(np.mean([r["l_ortho"] for r in runs])), 4),
            "H_v_norm_mean": round(float(np.mean([r["H_v_norm"] for r in runs])), 3),
            "H_t_norm_mean": round(float(np.mean([r["H_t_norm"] for r in runs])), 3),
            "active_erank_mean": round(float(np.mean([r["active_effective_rank"] for r in runs])), 2),
            "active_min_eig_mean": round(float(np.mean([r["active_min_eig"] for r in runs])), 4),
        }
        print(
            f"  router={r_type:13s} | acc={router_results[r_type]['acc_mean']:.2f}+/-{router_results[r_type]['acc_std']:.2f}% | "
            f"direct_c={router_results[r_type]['direct_conflict_mean']:.4f} | "
            f"all_c={router_results[r_type]['all_layer_conflict_mean']:.4f} | "
            f"L_ortho={router_results[r_type]['l_ortho_mean']:.4f} | erank={router_results[r_type]['active_erank_mean']:.2f}",
            flush=True,
        )

    lambdas = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    lam_tasks = [
        (l_val, dict(router_type="hybrid", lambda_ortho=l_val, seed=s))
        for l_val in lambdas
        for s in seeds
    ]
    lam_raw = list(pool.map(_worker_run, [kw for _, kw in lam_tasks]))

    lambda_sweep = []
    for idx_l, l_val in enumerate(lambdas):
        runs = lam_raw[idx_l * len(seeds) : (idx_l + 1) * len(seeds)]
        rec = {
            "lambda": l_val,
            "acc_mean": round(float(np.mean([r["acc"] for r in runs])), 2),
            "acc_std": round(float(np.std([r["acc"] for r in runs])), 2),
            "l_ortho_mean": round(float(np.mean([r["l_ortho"] for r in runs])), 4),
            "active_min_eig_mean": round(float(np.mean([r["active_min_eig"] for r in runs])), 4),
            "active_erank_mean": round(float(np.mean([r["active_effective_rank"] for r in runs])), 2),
        }
        lambda_sweep.append(rec)
        print(
            f"  lambda={l_val:4.2f} | acc={rec['acc_mean']:.2f}% | L_ortho={rec['l_ortho_mean']:.4f} | "
            f"lambda_min(G_I)={rec['active_min_eig_mean']:.4f} | erank={rec['active_erank_mean']:.2f}",
            flush=True,
        )

    return {"routers": router_results, "lambda_sweep": lambda_sweep}


def run_exp_c_evolution_dynamics(pool: ProcessPoolExecutor) -> Dict:
    print("\n[Exp C] Verifying Theorem 3: EMA Contraction vs. Two-Stage Stratified Evolution...", flush=True)
    configs = [
        ("passive_aggr", dict(router_type="hybrid", init_mode="progressive", record_trajectory=True, seed=42, lambda_ortho=0.0, beta_bounds=(0.50, 0.69), stratified_beta=False, two_stage=False)),
        ("cont_aggr", dict(router_type="hybrid", init_mode="progressive", record_trajectory=True, seed=42, lambda_ortho=0.20, beta_bounds=(0.50, 0.69), stratified_beta=False, two_stage=False)),
        ("cont_mod", dict(router_type="hybrid", init_mode="progressive", record_trajectory=True, seed=42, lambda_ortho=0.20, beta_bounds=(0.70, 0.89), stratified_beta=True, two_stage=False)),
        ("twostage_ours", dict(router_type="hybrid", init_mode="progressive", record_trajectory=True, seed=42, lambda_ortho=0.20, beta_bounds=(0.70, 0.89), stratified_beta=True, two_stage=True)),
    ]
    raw = list(pool.map(_worker_run, [kw for _, kw in configs]))

    trajectories = {"steps": [0, 28, 56, 84, 112, 140]}
    for (name, _), res in zip(configs, raw):
        trajectories[name] = {
            "l_ortho": res["traj_l_ortho"],
            "expert_sep": res["traj_sep"],
            "final_acc": round(res["acc"], 2),
            "final_erank": round(res["active_effective_rank"], 2),
        }
        print(
            f"  {name:14s} | L_ortho={res['traj_l_ortho']} | Sep={res['traj_sep']} | acc={res['acc']:.2f}%",
            flush=True,
        )
    return trajectories


def main():
    t0 = time.time()
    exp_a = run_exp_a_welch_bound()
    with ProcessPoolExecutor(max_workers=2) as pool:
        exp_b = run_exp_b_router_and_lambda(pool)
        exp_c = run_exp_c_evolution_dynamics(pool)

    payload = {
        "note": "Genuine uncalibrated CPU controlled synthetic verification of Theorems 1-3.",
        "exp_a_welch": exp_a,
        "exp_b_router_and_lambda": exp_b,
        "exp_c_evolution": exp_c,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path("results").mkdir(parents=True, exist_ok=True)
    Path("results/synthetic_verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCompleted genuine synthetic verification in {payload['elapsed_seconds']}s -> results/synthetic_verification.json", flush=True)


if __name__ == "__main__":
    main()
