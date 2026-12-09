import math
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityMaskContext:
    """Thread/process-local context passing batch modality masks to wrapped Transformer linear layers.

    Convention:
        0 -> visual token
        1 -> text token
    """

    _current_mask: Optional[torch.Tensor] = None

    @classmethod
    def set(cls, mask: Optional[torch.Tensor]) -> None:
        cls._current_mask = mask

    @classmethod
    def get(cls) -> Optional[torch.Tensor]:
        return cls._current_mask

    @classmethod
    @contextmanager
    def use(cls, mask: Optional[torch.Tensor]):
        prev = cls._current_mask
        cls._current_mask = mask
        try:
            yield
        finally:
            cls._current_mask = prev


class OrthoEvoLoRAExpert(nn.Module):
    """Low-rank LoRA expert adapter: Delta(x) = (alpha / r) * B (A x)."""

    def __init__(self, d_in: int, d_out: int, rank: int = 16, lora_alpha: float = 32.0):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = float(lora_alpha) / float(rank)

        self.A = nn.Parameter(torch.empty(rank, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.to(dtype=self.A.dtype)
        out = F.linear(F.linear(x_in, self.A), self.B) * self.scaling
        return out.to(dtype=x.dtype)


class HybridModalityRouter(nn.Module):
    """Modality-aware and baseline MoE routers.

    Supported ``router_type`` options:
        - ``"shared_linear"``: Modality-agnostic linear router over all N = N_V + N_T experts.
        - ``"dtr"``: EvoMoE-style Dynamic Token-aware Router (linear + MLP hyper-gate) over all N experts.
        - ``"hard_only"``: Dedicated disjoint routers (router_v, router_t) hard-partitioning E_V and E_T.
        - ``"hybrid"``: Disjoint modality routers (router_v, router_t) + adaptive sigmoid gate g_S(x) for E_S.
    """

    VALID_TYPES = ("shared_linear", "dtr", "hard_only", "hybrid")

    def __init__(
        self,
        d_in: int,
        num_vision_experts: int,
        num_text_experts: int,
        router_type: str = "hybrid",
        tau: float = 1.0,
    ):
        super().__init__()
        if router_type not in self.VALID_TYPES:
            raise ValueError(f"Unsupported router_type '{router_type}'; expected one of {self.VALID_TYPES}")

        self.d_in = d_in
        self.num_vision_experts = num_vision_experts
        self.num_text_experts = num_text_experts
        self.num_experts = num_vision_experts + num_text_experts
        self.router_type = router_type
        self.tau = tau

        if router_type in ("hard_only", "hybrid"):
            self.router_v = nn.Linear(d_in, num_vision_experts, bias=False)
            self.router_t = nn.Linear(d_in, num_text_experts, bias=False)
        else:
            self.wg = nn.Linear(d_in, self.num_experts, bias=False)
            if router_type == "dtr":
                hidden = max(d_in // 4, 16)
                self.hyper_gate = nn.Sequential(
                    nn.Linear(d_in, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, self.num_experts),
                )

        if router_type == "hybrid":
            self.shared_gate = nn.Linear(d_in, 1, bias=True)
        else:
            self.shared_gate = None

    def forward(
        self, x_flat: torch.Tensor, modality_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        w_dtype = self.router_v.weight.dtype if self.router_type in ("hard_only", "hybrid") else self.wg.weight.dtype
        x_in = x_flat.to(dtype=w_dtype)
        T = x_in.size(0)
        if self.router_type in ("hard_only", "hybrid"):
            probs = x_in.new_zeros((T, self.num_experts), dtype=torch.float32)
            vis_mask = modality_mask == 0
            txt_mask = ~vis_mask

            if vis_mask.any():
                logits_v = self.router_v(x_in[vis_mask]).float() / self.tau
                probs[vis_mask, : self.num_vision_experts] = F.softmax(logits_v, dim=-1)
            if txt_mask.any():
                logits_t = self.router_t(x_in[txt_mask]).float() / self.tau
                probs[txt_mask, self.num_vision_experts :] = F.softmax(logits_t, dim=-1)
        elif self.router_type == "dtr":
            logits = (self.wg(x_in) + self.hyper_gate(x_in)).float() / self.tau
            probs = F.softmax(logits, dim=-1)
        else:
            logits = self.wg(x_in).float() / self.tau
            probs = F.softmax(logits, dim=-1)

        g_shared = None
        if self.shared_gate is not None:
            g_shared = torch.sigmoid(self.shared_gate(x_in).float())

        return probs, g_shared


class StandardLoRALinear(nn.Module):
    """Drop-in single-LoRA wrapper for frozen nn.Linear (dense_lora baseline)."""

    def __init__(self, base_layer: nn.Linear, rank: int = 16, lora_alpha: float = 32.0):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_layer)}")
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.d_in = base_layer.in_features
        self.d_out = base_layer.out_features
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.expert = OrthoEvoLoRAExpert(self.d_in, self.d_out, rank, lora_alpha).to(
            device=base_layer.weight.device
        )
        self.training_stage = 2
        self.collect_diagnostics = False
        self.last_aux_dict: Dict[str, torch.Tensor] = {}

    def set_stage(self, stage: int) -> None:
        self.training_stage = stage

    def progressive_evolve_step(self) -> None:
        return None

    def forward(self, x: torch.Tensor, modality_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        base_out = self.base_layer(x)
        delta = self.expert(x)
        return base_out + delta.to(dtype=base_out.dtype)


class _AuxLossGradInjector(torch.autograd.Function):
    """Injects L_aux gradients into a module forward during checkpointed backward recomputation."""

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor, weight: float) -> torch.Tensor:
        ctx.weight = float(weight)
        ctx.aux_dtype = aux_loss.dtype
        ctx.aux_device = aux_loss.device
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_aux = torch.tensor(ctx.weight, device=ctx.aux_device, dtype=ctx.aux_dtype)
        return grad_output, grad_aux, None


class OrthoEvoLoRAMoELinear(nn.Module):
    """Drop-in replacement for a frozen ``nn.Linear`` layer implementing OrthoEvo-LoRA-MoE."""

    def __init__(
        self,
        base_layer: nn.Linear,
        num_vision_experts: int = 4,
        num_text_experts: int = 4,
        rank: int = 16,
        lora_alpha: float = 32.0,
        top_k: int = 2,
        router_type: str = "hybrid",
        init_mode: str = "progressive",
        beta_bounds: Tuple[float, float] = (0.70, 0.89),
        stratified_beta: bool = True,
        training_stage: int = 1,
        tau: float = 1.0,
        eps: float = 1e-8,
        init_noise_std: float = 1e-2,
    ):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_layer)}")
        if init_mode not in ("static", "progressive"):
            raise ValueError(f"Unsupported init_mode '{init_mode}'")

        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.d_in = base_layer.in_features
        self.d_out = base_layer.out_features
        self.num_vision_experts = num_vision_experts
        self.num_text_experts = num_text_experts
        self.num_experts = num_vision_experts + num_text_experts
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.top_k = top_k
        self.router_type = router_type
        self.use_shared_expert = router_type == "hybrid"
        self.init_mode = init_mode
        self.beta_bounds = beta_bounds
        self.stratified_beta = stratified_beta
        self.training_stage = training_stage
        self.eps = eps

        if router_type in ("hard_only", "hybrid"):
            max_k = min(num_vision_experts, num_text_experts)
        else:
            max_k = self.num_experts
        if not (1 <= top_k <= max_k):
            raise ValueError(f"top_k={top_k} must lie in [1, {max_k}] for router_type='{router_type}'")

        self.router = HybridModalityRouter(
            d_in=self.d_in,
            num_vision_experts=num_vision_experts,
            num_text_experts=num_text_experts,
            router_type=router_type,
            tau=tau,
        )

        self.vision_experts = nn.ModuleList(
            [OrthoEvoLoRAExpert(self.d_in, self.d_out, rank, lora_alpha) for _ in range(num_vision_experts)]
        )
        self.text_experts = nn.ModuleList(
            [OrthoEvoLoRAExpert(self.d_in, self.d_out, rank, lora_alpha) for _ in range(num_text_experts)]
        )
        self.shared_expert = (
            OrthoEvoLoRAExpert(self.d_in, self.d_out, rank, lora_alpha) if self.use_shared_expert else None
        )

        if init_mode == "progressive":
            self.init_progressive_from_seeds(noise_std=init_noise_std)
        else:
            self.init_static_from_seed(noise_std=0.0)

        target_device = base_layer.weight.device
        self.router.to(device=target_device)
        self.vision_experts.to(device=target_device)
        self.text_experts.to(device=target_device)
        if self.shared_expert is not None:
            self.shared_expert.to(device=target_device)

        self.collect_diagnostics: bool = True
        self.aux_grad_scale: float = 0.0
        self.last_aux_dict: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def init_progressive_from_seeds(self, noise_std: float = 1e-2) -> None:
        """Initialize evolved experts in each pool from their respective modality seed (A perturbed, B=0)."""
        seed_v = self.vision_experts[0]
        for exp in self.vision_experts[1:]:
            exp.A.copy_(seed_v.A)
            if noise_std > 0:
                exp.A.add_(torch.randn_like(exp.A) * noise_std)
            exp.B.zero_()

        seed_t = self.text_experts[0]
        for exp in self.text_experts[1:]:
            exp.A.copy_(seed_t.A)
            if noise_std > 0:
                exp.A.add_(torch.randn_like(exp.A) * noise_std)
            exp.B.zero_()

    @torch.no_grad()
    def init_static_from_seed(self, noise_std: float = 0.0) -> None:
        """Static replication baseline: clone one shared seed LoRA across all experts."""
        seed = self.vision_experts[0]
        for pool in (self.vision_experts, self.text_experts):
            for exp in pool:
                exp.A.copy_(seed.A)
                if noise_std > 0:
                    exp.A.add_(torch.randn_like(exp.A) * noise_std)
                exp.B.zero_()

    def set_stage(self, stage: int) -> None:
        if stage not in (1, 2):
            raise ValueError(f"training_stage must be 1 or 2, got {stage}")
        self.training_stage = stage

    def _resolve_modality_mask(self, x: torch.Tensor, modality_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if modality_mask is None:
            modality_mask = ModalityMaskContext.get()

        if modality_mask is None:
            if x.dim() >= 2:
                return torch.ones(x.shape[:-1], dtype=torch.long, device=x.device)
            return torch.ones((1,), dtype=torch.long, device=x.device)

        if modality_mask.device != x.device:
            modality_mask = modality_mask.to(x.device)

        if x.dim() == 3 and modality_mask.dim() == 2:
            # Handle autoregressive KV-cache decoding steps where x has seq_len=1 (any beam size)
            if x.size(1) == 1:
                return torch.ones((x.size(0), 1), dtype=torch.long, device=x.device)

            # Expand batch dimension for beam search prefill if needed
            if x.size(0) != modality_mask.size(0) and x.size(0) % modality_mask.size(0) == 0:
                repeat_factor = x.size(0) // modality_mask.size(0)
                modality_mask = modality_mask.repeat_interleave(repeat_factor, dim=0)

            # Handle LLaVA single-<image>-token sequence expansion inside backbone forward
            if x.size(1) > modality_mask.size(1):
                extra = x.size(1) - modality_mask.size(1)
                expanded_rows: List[torch.Tensor] = []
                for b in range(modality_mask.size(0)):
                    row = modality_mask[b]
                    zero_pos = (row == 0).nonzero(as_tuple=False)
                    if zero_pos.numel() > 0:
                        idx0 = int(zero_pos[0].item())
                        pad_zeros = torch.zeros(extra, dtype=row.dtype, device=row.device)
                        new_row = torch.cat([row[: idx0 + 1], pad_zeros, row[idx0 + 1 :]], dim=0)
                    else:
                        pad_ones = torch.ones(extra, dtype=row.dtype, device=row.device)
                        new_row = torch.cat([row, pad_ones], dim=0)
                    expanded_rows.append(new_row)
                modality_mask = torch.stack(expanded_rows, dim=0)
            elif x.size(1) != modality_mask.size(1) or x.size(0) != modality_mask.size(0):
                raise ValueError(
                    f"Shape mismatch between x {tuple(x.shape)} and modality_mask {tuple(modality_mask.shape)}"
                )
        return modality_mask

    def _select_topk(self, probs: torch.Tensor, m_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        T = probs.size(0)
        if self.router_type in ("hard_only", "hybrid"):
            topk_probs = probs.new_zeros((T, self.top_k))
            topk_indices = torch.zeros((T, self.top_k), dtype=torch.long, device=probs.device)
            vis_mask = m_flat == 0
            txt_mask = ~vis_mask

            if vis_mask.any():
                pv, iv = torch.topk(probs[vis_mask, : self.num_vision_experts], self.top_k, dim=-1)
                topk_probs[vis_mask] = pv
                topk_indices[vis_mask] = iv
            if txt_mask.any():
                pt, it = torch.topk(probs[txt_mask, self.num_vision_experts :], self.top_k, dim=-1)
                topk_probs[txt_mask] = pt
                topk_indices[txt_mask] = it + self.num_vision_experts
        else:
            topk_probs, topk_indices = torch.topk(probs, self.top_k, dim=-1)

        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + self.eps)
        return topk_probs, topk_indices

    def compute_per_pool_aux_loss(
        self, probs: torch.Tensor, topk_indices: torch.Tensor, m_flat: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        device = probs.device
        vis_mask = m_flat == 0
        txt_mask = ~vis_mask
        N_V = self.num_vision_experts
        N_T = self.num_text_experts
        N = self.num_experts

        H_v = torch.tensor(0.0, device=device)
        H_t = torch.tensor(0.0, device=device)
        H_v_norm = torch.tensor(0.0, device=device)
        H_t_norm = torch.tensor(0.0, device=device)

        if self.router_type in ("hard_only", "hybrid"):
            pool_losses: List[torch.Tensor] = []
            if vis_mask.any():
                probs_v = probs[vis_mask, :N_V]
                P_v = probs_v.mean(dim=0)
                f_v = (
                    F.one_hot(topk_indices[vis_mask], num_classes=N_V)
                    .float()
                    .sum(dim=1)
                    .mean(dim=0)
                    / self.top_k
                )
                pool_losses.append(N_V * torch.sum(f_v * P_v))
                H_v = -torch.sum(P_v * torch.log(P_v + self.eps))
                H_v_norm = H_v / math.log(N_V) if N_V > 1 else torch.tensor(1.0, device=device)

            if txt_mask.any():
                probs_t = probs[txt_mask, N_V:]
                P_t = probs_t.mean(dim=0)
                f_t = (
                    F.one_hot(topk_indices[txt_mask] - N_V, num_classes=N_T)
                    .float()
                    .sum(dim=1)
                    .mean(dim=0)
                    / self.top_k
                )
                pool_losses.append(N_T * torch.sum(f_t * P_t))
                H_t = -torch.sum(P_t * torch.log(P_t + self.eps))
                H_t_norm = H_t / math.log(N_T) if N_T > 1 else torch.tensor(1.0, device=device)

            if pool_losses:
                l_aux = torch.stack(pool_losses).mean()
            else:
                l_aux = torch.tensor(0.0, device=device)
        else:
            P_all = probs.mean(dim=0)
            f_all = (
                F.one_hot(topk_indices, num_classes=N).float().sum(dim=1).mean(dim=0) / self.top_k
            )
            l_aux = N * torch.sum(f_all * P_all)

            if vis_mask.any():
                P_v_full = probs[vis_mask].mean(dim=0)
                H_v = -torch.sum(P_v_full * torch.log(P_v_full + self.eps))
                H_v_norm = H_v / math.log(N) if N > 1 else torch.tensor(1.0, device=device)
            if txt_mask.any():
                P_t_full = probs[txt_mask].mean(dim=0)
                H_t = -torch.sum(P_t_full * torch.log(P_t_full + self.eps))
                H_t_norm = H_t / math.log(N) if N > 1 else torch.tensor(1.0, device=device)

        P_global = probs.mean(dim=0)
        H_global = -torch.sum(P_global * torch.log(P_global + self.eps))
        H_global_norm = H_global / math.log(N) if N > 1 else torch.tensor(1.0, device=device)

        return {
            "l_aux": l_aux,
            "H_v": H_v.detach(),
            "H_t": H_t.detach(),
            "H_v_norm": H_v_norm.detach(),
            "H_t_norm": H_t_norm.detach(),
            "H_global": H_global.detach(),
            "H_global_norm": H_global_norm.detach(),
        }

    def _pool_gram_stats(
        self, experts: nn.ModuleList, include_diagnostics: Optional[bool] = None
    ) -> Dict[str, torch.Tensor]:
        if include_diagnostics is None:
            include_diagnostics = not self.training
        N_m = len(experts)
        r = self.rank
        M_m = N_m * r
        A_cat = torch.stack([exp.A for exp in experts], dim=0).reshape(M_m, self.d_in).float()
        row_norms = torch.norm(A_cat, p=2, dim=1, keepdim=True).clamp_min(self.eps)
        A_hat = A_cat / row_norms
        G = torch.matmul(A_hat, A_hat.t())

        eye = torch.eye(M_m, dtype=torch.bool, device=G.device)
        off_diag_sq = G[~eye].pow(2)
        l_ortho = off_diag_sq.sum() / float(M_m * (M_m - 1))

        if include_diagnostics:
            with torch.no_grad():
                expert_ids = torch.arange(N_m, device=G.device).repeat_interleave(r)
                same_exp = (expert_ids.unsqueeze(0) == expert_ids.unsqueeze(1)) & (~eye)
                diff_exp = expert_ids.unsqueeze(0) != expert_ids.unsqueeze(1)
                intra_overlap = G[same_exp].pow(2).mean() if same_exp.any() else torch.tensor(0.0, device=G.device)
                inter_overlap = G[diff_exp].pow(2).mean() if diff_exp.any() else torch.tensor(0.0, device=G.device)

                sigmas = torch.linalg.svdvals(A_hat)
                p = sigmas / (sigmas.sum() + 1e-12)
                erank = torch.exp(-torch.sum(p * torch.log(p + 1e-12)))
                min_eig = sigmas.min().pow(2) if A_hat.size(0) <= A_hat.size(1) else torch.tensor(0.0, device=A_hat.device)
        else:
            zero = torch.tensor(0.0, device=G.device)
            intra_overlap = zero
            inter_overlap = zero
            min_eig = zero
            erank = zero

        return {
            "l_ortho": l_ortho,
            "intra_overlap": intra_overlap,
            "inter_overlap": inter_overlap,
            "min_eig": min_eig,
            "effective_rank": erank,
            "gram_matrix": G.detach(),
        }

    def compute_orthogonal_penalty(self, include_diagnostics: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        """Compute exact unified normalized Gram subspace orthogonality penalty over both modality pools."""
        stats_v = self._pool_gram_stats(self.vision_experts, include_diagnostics=include_diagnostics)
        stats_t = self._pool_gram_stats(self.text_experts, include_diagnostics=include_diagnostics)
        return {
            "l_ortho": 0.5 * (stats_v["l_ortho"] + stats_t["l_ortho"]),
            "l_ortho_v": stats_v["l_ortho"].detach(),
            "l_ortho_t": stats_t["l_ortho"].detach(),
            "intra_overlap": 0.5 * (stats_v["intra_overlap"] + stats_t["intra_overlap"]),
            "inter_overlap": 0.5 * (stats_v["inter_overlap"] + stats_t["inter_overlap"]),
            "min_eig_pool": torch.minimum(stats_v["min_eig"], stats_t["min_eig"]),
            "effective_rank": 0.5 * (stats_v["effective_rank"] + stats_t["effective_rank"]),
        }

    @torch.no_grad()
    def compute_active_subspace_conditioning(
        self, topk_indices: torch.Tensor, m_flat: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Measure min eigenvalue and effective rank on actually routed active expert sets (Theorem 2)."""
        device = topk_indices.device
        vis_mask = m_flat == 0
        txt_mask = ~vis_mask
        min_eigs: List[torch.Tensor] = []
        eranks: List[torch.Tensor] = []

        for pool_mask, experts, offset in (
            (vis_mask, self.vision_experts, 0),
            (txt_mask, self.text_experts, self.num_vision_experts),
        ):
            if not pool_mask.any():
                continue
            local_topk = topk_indices[pool_mask]
            # Evaluate on unique active expert tuples observed in batch (capped for fast profiling)
            unique_sets = torch.unique(torch.sort(local_topk, dim=-1).values, dim=0)
            for active_row in unique_sets[:16]:
                selected = []
                for idx in active_row.tolist():
                    if offset <= idx < offset + len(experts):
                        selected.append(experts[idx - offset].A)
                    elif idx < self.num_vision_experts:
                        selected.append(self.vision_experts[idx].A)
                    else:
                        selected.append(self.text_experts[idx - self.num_vision_experts].A)
                A_act = torch.cat(selected, dim=0).float()
                A_hat = A_act / torch.norm(A_act, p=2, dim=1, keepdim=True).clamp_min(self.eps)
                sigmas = torch.linalg.svdvals(A_hat)
                p = sigmas / (sigmas.sum() + 1e-12)
                erank = torch.exp(-torch.sum(p * torch.log(p + 1e-12)))
                min_eig = sigmas.min().pow(2) if A_hat.size(0) <= A_hat.size(1) else torch.tensor(0.0, device=device)
                min_eigs.append(min_eig)
                eranks.append(erank)

        if not min_eigs:
            return {
                "active_min_eig": torch.tensor(0.0, device=device),
                "active_effective_rank": torch.tensor(0.0, device=device),
            }
        return {
            "active_min_eig": torch.stack(min_eigs).min(),
            "active_effective_rank": torch.stack(eranks).mean(),
        }

    def forward(
        self, x: torch.Tensor, modality_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        base_out = self.base_layer(x)
        resolved_mask = self._resolve_modality_mask(x, modality_mask)

        x_flat = x.reshape(-1, self.d_in)
        m_flat = resolved_mask.reshape(-1)

        probs, g_shared = self.router(x_flat, m_flat)
        topk_probs, topk_indices = self._select_topk(probs, m_flat)

        delta = x_flat.new_zeros((x_flat.size(0), self.d_out), dtype=base_out.dtype)

        N_V = self.num_vision_experts
        for k_idx in range(self.num_experts):
            selected_mask = topk_indices == k_idx
            if not selected_mask.any():
                continue
            token_indices, k_pos = torch.where(selected_mask)
            expert_in = x_flat[token_indices]

            if k_idx < N_V:
                expert = self.vision_experts[k_idx]
                is_seed = k_idx == 0
            else:
                expert = self.text_experts[k_idx - N_V]
                is_seed = (k_idx - N_V) == 0

            expert_out = expert(expert_in)
            if self.training_stage == 1 and self.init_mode == "progressive" and not is_seed:
                # Stage 1 protects evolved experts from premature task gradient overwrite;
                # their parameters remain differentiable w.r.t. L_ortho.
                expert_out = expert_out.detach()

            weights = topk_probs[token_indices, k_pos].unsqueeze(-1).to(expert_out.dtype)
            delta.index_add_(0, token_indices, (expert_out * weights).to(delta.dtype))

        if self.use_shared_expert and self.shared_expert is not None and g_shared is not None:
            shared_out = self.shared_expert(x_flat)
            delta = delta + (g_shared.to(shared_out.dtype) * shared_out).to(delta.dtype)

        out = base_out + delta.reshape_as(base_out)

        if self.training or self.collect_diagnostics:
            aux_stats = self.compute_per_pool_aux_loss(probs, topk_indices, m_flat)
            if (
                self.training
                and self.aux_grad_scale > 0.0
                and torch.is_grad_enabled()
                and aux_stats["l_aux"].requires_grad
            ):
                out = _AuxLossGradInjector.apply(out, aux_stats["l_aux"], self.aux_grad_scale)
            ortho_stats = self.compute_orthogonal_penalty()
            if self.training:
                active_stats = {
                    "active_min_eig": torch.tensor(0.0, device=x.device),
                    "active_effective_rank": torch.tensor(0.0, device=x.device),
                }
            else:
                active_stats = self.compute_active_subspace_conditioning(topk_indices, m_flat)

            self.last_aux_dict = {
                **aux_stats,
                **ortho_stats,
                **active_stats,
                "mean_shared_gate": (
                    g_shared.mean().detach() if g_shared is not None else torch.tensor(0.0, device=x.device)
                ),
            }
        else:
            self.last_aux_dict = {}
        return out

    @torch.no_grad()
    def progressive_evolve_step(self) -> None:
        """Stage 1 dual-seed stratified EMA evolution within each modality pool independently."""
        if self.training_stage != 1 or self.init_mode != "progressive":
            return

        beta_min, beta_max = self.beta_bounds
        for pool in (self.vision_experts, self.text_experts):
            num_evolved = len(pool) - 1
            if num_evolved <= 0:
                continue
            seed_A, seed_B = pool[0].A, pool[0].B
            for idx in range(1, len(pool)):
                if self.stratified_beta:
                    if num_evolved == 1:
                        beta = 0.5 * (beta_min + beta_max)
                    else:
                        beta = beta_min + ((idx - 1) / float(num_evolved - 1)) * (beta_max - beta_min)
                else:
                    beta = 0.5 * (beta_min + beta_max)
                pool[idx].A.mul_(beta).add_(seed_A, alpha=1.0 - beta)
                pool[idx].B.mul_(beta).add_(seed_B, alpha=1.0 - beta)


def _get_parent_module(root: nn.Module, dotted_name: str) -> Tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_orthoevo_lora_moe(
    model: nn.Module,
    target_module_names: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
    exclude_module_names: Tuple[str, ...] = (
        "visual",
        "vision_tower",
        "vision_model",
        "multi_modal_projector",
        "mm_projector",
        "merger",
    ),
    layer_indices: Optional[List[int]] = None,
    single_lora: bool = False,
    **moe_kwargs,
) -> Tuple[List[nn.Module], Dict[str, int]]:
    """Freeze backbone and wrap targeted LLM linear layers with OrthoEvoLoRAMoELinear or StandardLoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    targets: List[Tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        parts = name.split(".")
        leaf = parts[-1]
        if leaf not in target_module_names:
            continue
        if any(part in exclude_module_names for part in parts):
            continue
        if layer_indices is not None:
            matched = False
            for idx in layer_indices:
                if f".{idx}." in name or name.startswith(f"{idx}."):
                    matched = True
                    break
            if not matched:
                continue
        targets.append((name, module))

    wrapped_modules: List[nn.Module] = []
    for name, linear_mod in targets:
        parent, attr = _get_parent_module(model, name)
        if single_lora:
            wrapped: nn.Module = StandardLoRALinear(
                linear_mod,
                rank=moe_kwargs.get("rank", 16),
                lora_alpha=moe_kwargs.get("lora_alpha", 32.0),
            )
        else:
            wrapped = OrthoEvoLoRAMoELinear(linear_mod, **moe_kwargs)
        setattr(parent, attr, wrapped)
        wrapped_modules.append(wrapped)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = {
        "num_wrapped_layers": len(wrapped_modules),
        "total_params": total_params,
        "trainable_params": trainable_params,
    }
    return wrapped_modules, summary


def collect_moe_losses(moe_modules: List[nn.Module]) -> Dict[str, torch.Tensor]:
    """Aggregate differentiable losses and detached diagnostic metrics across all wrapped layers."""
    if not moe_modules:
        raise ValueError("moe_modules cannot be empty")

    dev = next(moe_modules[0].parameters()).device
    sample_dicts = [m.last_aux_dict for m in moe_modules if getattr(m, "last_aux_dict", None)]
    if not sample_dicts:
        zero = torch.tensor(0.0, device=dev)
        return {
            "l_aux": zero,
            "l_ortho": zero,
            "H_v_norm": zero,
            "H_t_norm": zero,
            "effective_rank": zero,
            "active_min_eig": zero,
            "active_effective_rank": zero,
            "mean_shared_gate": zero,
        }

    keys_all = list(sample_dicts[0].keys())
    aggregated: Dict[str, torch.Tensor] = {}
    for k in keys_all:
        vals = [d[k].to(dev) for d in sample_dicts if k in d]
        aggregated[k] = torch.stack(vals).mean()

    if torch.is_grad_enabled() and any(
        isinstance(m, OrthoEvoLoRAMoELinear)
        and m.training
        and not m.last_aux_dict.get("l_ortho", torch.tensor(0.0)).requires_grad
        for m in moe_modules
    ):
        live_ortho = [
            m.compute_orthogonal_penalty(include_diagnostics=False)["l_ortho"].to(dev)
            for m in moe_modules
            if isinstance(m, OrthoEvoLoRAMoELinear)
        ]
        if live_ortho:
            aggregated["l_ortho"] = torch.stack(live_ortho).mean()

    return aggregated


def set_moe_stage(moe_modules: List[nn.Module], stage: int) -> None:
    for m in moe_modules:
        m.set_stage(stage)


def step_progressive_evolution(moe_modules: List[nn.Module]) -> None:
    for m in moe_modules:
        m.progressive_evolve_step()


def set_moe_collect_diagnostics(moe_modules: List[nn.Module], enabled: bool) -> None:
    for m in moe_modules:
        if hasattr(m, "collect_diagnostics"):
            m.collect_diagnostics = enabled
        if not enabled and hasattr(m, "last_aux_dict"):
            m.last_aux_dict = {}


def set_moe_aux_grad_scale(moe_modules: List[nn.Module], scale: float) -> None:
    for m in moe_modules:
        if hasattr(m, "aux_grad_scale"):
            m.aux_grad_scale = float(scale)


def save_orthoevo_adapter(model: nn.Module, moe_config: Dict, save_path) -> None:
    """Save trainable OrthoEvo-MoE / StandardLoRA weights (excluding frozen base_layer) plus injection config."""
    adapter_sd: Dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (OrthoEvoLoRAMoELinear, StandardLoRALinear)):
            for pname, param in mod.named_parameters():
                if pname.startswith("base_layer."):
                    continue
                full_key = f"{mod_name}.{pname}" if mod_name else pname
                adapter_sd[full_key] = param.detach().cpu().clone()

    payload = {
        "moe_config": dict(moe_config),
        "state_dict": adapter_sd,
    }
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)


def load_orthoevo_adapter(model: nn.Module, load_path, target_stage: int = 2) -> Tuple[List[nn.Module], Dict]:
    """Re-inject adapter modules from saved moe_config and load weights into model."""
    try:
        payload = torch.load(load_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(load_path, map_location="cpu")

    if not isinstance(payload, dict) or "moe_config" not in payload or "state_dict" not in payload:
        raise ValueError(f"Invalid OrthoEvo adapter checkpoint format at {load_path}")

    moe_config = dict(payload["moe_config"])
    inject_keys = (
        "target_module_names",
        "exclude_module_names",
        "layer_indices",
        "single_lora",
        "num_vision_experts",
        "num_text_experts",
        "rank",
        "lora_alpha",
        "top_k",
        "router_type",
        "init_mode",
        "beta_bounds",
        "stratified_beta",
        "tau",
    )
    kwargs = {k: moe_config[k] for k in inject_keys if k in moe_config}
    for tup_key in ("target_module_names", "exclude_module_names", "beta_bounds"):
        if tup_key in kwargs and isinstance(kwargs[tup_key], list):
            kwargs[tup_key] = tuple(kwargs[tup_key])
    kwargs["training_stage"] = target_stage

    moe_modules, _summary = inject_orthoevo_lora_moe(model, **kwargs)
    saved_sd: Dict[str, torch.Tensor] = payload["state_dict"]
    model_sd = model.state_dict()
    missing_in_model = [k for k in saved_sd.keys() if k not in model_sd]
    if missing_in_model:
        raise RuntimeError(
            f"Adapter checkpoint {load_path} has {len(missing_in_model)} unmatched keys, "
            f"e.g. {missing_in_model[:5]}"
        )
    incompat = model.load_state_dict(saved_sd, strict=False)
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected keys during load_state_dict: {incompat.unexpected_keys[:5]}")

    set_moe_stage(moe_modules, target_stage)
    return moe_modules, moe_config
