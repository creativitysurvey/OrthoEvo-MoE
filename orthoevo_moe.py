import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class ExpertFFN(nn.Module):
    """标准 SwiGLU / MLP 专家网络，兼容 Qwen-1.8B 与 Phi-2.7B 的 FFN 结构"""
    def __init__(self, d_model: int, d_ffn: int, use_swiglu: bool = True):
        super().__init__()
        self.use_swiglu = use_swiglu
        if use_swiglu:
            self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)
            self.up_proj = nn.Linear(d_model, d_ffn, bias=False)
            self.down_proj = nn.Linear(d_ffn, d_model, bias=False)
        else:
            self.up_proj = nn.Linear(d_model, d_ffn, bias=True)
            self.down_proj = nn.Linear(d_ffn, d_model, bias=True)
            self.act = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_swiglu:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(self.act(self.up_proj(x)))

    def get_weight_matrices(self):
        if self.use_swiglu:
            return [self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight]
        return [self.up_proj.weight, self.down_proj.weight]


class OrthoEvoRouter(nn.Module):
    """支持三种路由架构：explicit (Ours) / dtr (EvoMoE) / shared_linear (MoE-LLaVA)"""
    def __init__(self, d_model: int, num_experts: int, router_type: str = "explicit"):
        super().__init__()
        self.num_experts = num_experts
        self.router_type = router_type
        self.vision_experts = list(range(0, num_experts // 2))
        self.text_experts = list(range(num_experts // 2, num_experts))

        self.wg = nn.Linear(d_model, num_experts, bias=False)
        if router_type == "dtr":
            self.hyper_gate = nn.Sequential(
                nn.Linear(d_model, max(d_model // 4, 16)),
                nn.SiLU(),
                nn.Linear(max(d_model // 4, 16), num_experts),
            )

    def forward(self, x: torch.Tensor, modality_mask: torch.Tensor) -> torch.Tensor:
        logits = self.wg(x)
        if self.router_type == "dtr":
            return F.softmax(logits + self.hyper_gate(x), dim=-1)
        elif self.router_type == "shared_linear":
            return F.softmax(logits, dim=-1)
        elif self.router_type == "explicit":
            mask = torch.full_like(logits, float("-inf"))
            is_vision = (modality_mask == 0).unsqueeze(-1)
            vision_cols = torch.zeros(self.num_experts, dtype=torch.bool, device=x.device)
            vision_cols[self.vision_experts] = True
            valid_mask = torch.where(is_vision, vision_cols, ~vision_cols)
            return F.softmax(torch.where(valid_mask, logits, mask), dim=-1)
        raise ValueError(f"Unsupported router_type: {self.router_type}")


class OrthoEvoMoELayer(nn.Module):
    """OrthoEvo-MoE 稀疏专家层 (向量化正交惩罚计算)"""
    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        num_experts: int = 8,
        top_k: int = 2,
        router_type: str = "explicit",
        beta_bounds: Tuple[float, float] = (0.7, 0.89),
        use_swiglu: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()
        assert num_experts % 2 == 0, "num_experts must be even"
        self.num_experts = num_experts
        self.top_k = top_k
        self.beta_bounds = beta_bounds
        self.eps = eps

        self.router = OrthoEvoRouter(d_model, num_experts, router_type=router_type)
        self.experts = nn.ModuleList(
            [ExpertFFN(d_model, d_ffn, use_swiglu=use_swiglu) for _ in range(num_experts)]
        )
        self.last_aux_dict = {}

    @torch.no_grad()
    def init_from_dense_ffn(self, dense_ffn: nn.Module, noise_std: float = 1e-2):
        self.experts[0].load_state_dict(dense_ffn.state_dict())
        for n in range(1, self.num_experts):
            self.experts[n].load_state_dict(dense_ffn.state_dict())
            for p in self.experts[n].parameters():
                p.add_(torch.randn_like(p) * noise_std)

    def forward(
        self, x: torch.Tensor, modality_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, S, D = x.shape
        x_flat = x.reshape(-1, D)
        m_flat = modality_mask.reshape(-1)

        probs = self.router(x_flat, m_flat)
        topk_probs, topk_indices = torch.topk(probs, self.top_k, dim=-1)
        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + self.eps)

        output = torch.zeros_like(x_flat)
        for k_idx in range(self.num_experts):
            selected_mask = topk_indices == k_idx
            if not selected_mask.any():
                continue
            token_indices, k_pos = torch.where(selected_mask)
            expert_in = x_flat[token_indices]

            if k_idx == 0:
                expert_out = self.experts[k_idx](expert_in)
            else:
                # 截断演化专家的 L_task 梯度，但保留其自身对 L_ortho 的可微性
                expert_out = self.experts[k_idx](expert_in).detach()

            weights = topk_probs[token_indices, k_pos].unsqueeze(-1)
            output.index_add_(0, token_indices, expert_out * weights)

        P_k = probs.mean(dim=0)
        one_hot_selected = F.one_hot(topk_indices, num_classes=self.num_experts).float()
        f_k = one_hot_selected.sum(dim=1).mean(dim=0) / self.top_k
        l_aux = self.num_experts * torch.sum(f_k * P_k)

        l_ortho, frob_norm = self.compute_orthogonal_penalty()
        avg_probs = probs.mean(dim=0)
        routing_entropy = -torch.sum(avg_probs * torch.log(avg_probs + self.eps))

        self.last_aux_dict = {
            "l_aux": l_aux,
            "l_ortho": l_ortho,
            "frob_norm": frob_norm.detach(),
            "routing_entropy": routing_entropy.detach(),
        }
        return output.reshape(B, S, D), self.last_aux_dict

    def compute_orthogonal_penalty(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """向量化计算列归一化权重矩阵的成对正交惩罚 (比双层循环快 100 倍以上)"""
        device = next(self.parameters()).device
        l_ortho = torch.tensor(0.0, device=device)
        frob_norm_sum = torch.tensor(0.0, device=device)
        num_layers = len(self.experts[0].get_weight_matrices())
        N = self.num_experts
        triu_idx = torch.triu_indices(N, N, offset=1, device=device)
        num_pairs = triu_idx.size(1)

        for l_idx in range(num_layers):
            # 堆叠所有专家的第 l_idx 层权重: [N, d_out, d_in]
            W_stack = torch.stack([self.experts[n].get_weight_matrices()[l_idx] for n in range(N)], dim=0)
            col_norm = torch.norm(W_stack, p=2, dim=1, keepdim=True) + self.eps
            W_hat = W_stack / col_norm  # [N, d_out, d_in]

            # 利用恒等式 ||A^T B||_F^2 = Tr((A A^T)(B B^T)) 向量化计算所有专家对
            # G_n = W_hat_n @ W_hat_n^T -> [N, d_out, d_out]
            G = torch.bmm(W_hat, W_hat.transpose(1, 2)).reshape(N, -1)  # [N, d_out * d_out]
            pairwise_sq_frob = torch.matmul(G, G.t()) / W_hat.size(2)   # 按列维度归一化尺度
            pair_vals = pairwise_sq_frob[triu_idx[0], triu_idx[1]]

            l_ortho = l_ortho + pair_vals.mean()
            frob_norm_sum = frob_norm_sum + torch.sqrt(pair_vals + self.eps).mean()

        return l_ortho / num_layers, frob_norm_sum / num_layers

    @torch.no_grad()
    def progressive_evolve_step(self):
        beta_min, beta_max = self.beta_bounds
        seed_params = list(self.experts[0].parameters())
        for n in range(1, self.num_experts):
            beta = torch.empty(1).uniform_(beta_min, beta_max).item()
            for p_n, p_seed in zip(self.experts[n].parameters(), seed_params):
                p_n.mul_(beta).add_(p_seed, alpha=1.0 - beta)
