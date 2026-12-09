import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
import tempfile

from orthoevo_moe import (
    ModalityMaskContext,
    OrthoEvoLoRAMoELinear,
    StandardLoRALinear,
    collect_moe_losses,
    inject_orthoevo_lora_moe,
    load_orthoevo_adapter,
    save_orthoevo_adapter,
    set_moe_collect_diagnostics,
    set_moe_stage,
    step_progressive_evolution,
)


def test_dual_pool_task_gradient_flow():
    torch.manual_seed(42)
    base = nn.Linear(64, 96)
    layer = OrthoEvoLoRAMoELinear(
        base,
        num_vision_experts=4,
        num_text_experts=4,
        rank=8,
        top_k=2,
        router_type="hybrid",
        init_mode="progressive",
        training_stage=1,
    )
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-2)
    x = torch.randn(4, 16, 64)
    m = torch.cat([torch.zeros(4, 10, dtype=torch.long), torch.ones(4, 6, dtype=torch.long)], dim=1)

    # Step 1 (B starts at 0, so B.grad on both seeds & shared must be non-zero from L_task alone)
    opt.zero_grad()
    out = layer(x, m)
    loss_task = out.pow(2).mean()
    loss_task.backward()

    assert layer.vision_experts[0].B.grad is not None and layer.vision_experts[0].B.grad.abs().max() > 0, (
        "Vision seed B must receive L_task grad in Stage 1"
    )
    assert layer.text_experts[0].B.grad is not None and layer.text_experts[0].B.grad.abs().max() > 0, (
        "Text seed B must receive L_task grad in Stage 1"
    )
    assert layer.shared_expert.B.grad is not None and layer.shared_expert.B.grad.abs().max() > 0, (
        "Shared expert B must receive L_task grad"
    )
    for exp in list(layer.vision_experts[1:]) + list(layer.text_experts[1:]):
        assert exp.A.grad is None or exp.A.grad.abs().max() == 0, "Evolved A must be detached from L_task in Stage 1"
        assert exp.B.grad is None or exp.B.grad.abs().max() == 0, "Evolved B must be detached from L_task in Stage 1"
    opt.step()
    layer.progressive_evolve_step()

    # Step 2 (now B != 0): verify BOTH A and B of both modality seeds get L_task grad in Stage 1
    opt.zero_grad()
    out = layer(x, m)
    loss_task = out.pow(2).mean()
    loss_task.backward()
    assert layer.vision_experts[0].A.grad is not None and layer.vision_experts[0].A.grad.abs().max() > 0
    assert layer.text_experts[0].A.grad is not None and layer.text_experts[0].A.grad.abs().max() > 0
    opt.step()

    # Stage 2: ALL experts in both pools must receive L_task gradients
    layer.set_stage(2)
    opt.zero_grad()
    out = layer(x, m)
    loss_task = out.pow(2).mean()
    loss_task.backward()
    for n, exp in enumerate(layer.vision_experts):
        assert exp.A.grad is not None and exp.A.grad.abs().max() > 0, f"Vision expert {n} A missing Stage 2 grad"
        assert exp.B.grad is not None and exp.B.grad.abs().max() > 0, f"Vision expert {n} B missing Stage 2 grad"
    for n, exp in enumerate(layer.text_experts):
        assert exp.A.grad is not None and exp.A.grad.abs().max() > 0, f"Text expert {n} A missing Stage 2 grad"
        assert exp.B.grad is not None and exp.B.grad.abs().max() > 0, f"Text expert {n} B missing Stage 2 grad"
    print("[PASS] Check 1: Dual-pool task gradient flow in Stage 1 & Stage 2")


def test_zero_cross_modal_gradient_leakage():
    torch.manual_seed(7)
    base = nn.Linear(64, 64)
    layer = OrthoEvoLoRAMoELinear(
        base,
        num_vision_experts=4,
        num_text_experts=4,
        rank=4,
        top_k=2,
        router_type="hybrid",
        init_mode="progressive",
        training_stage=2,
    )
    # Force non-zero B so both A and B would receive task gradients if leaked
    with torch.no_grad():
        for pool in (layer.vision_experts, layer.text_experts, [layer.shared_expert]):
            for exp in pool:
                exp.B.normal_(0.0, 0.1)

    x = torch.randn(3, 12, 64)
    m = torch.cat([torch.zeros(3, 8, dtype=torch.long), torch.ones(3, 4, dtype=torch.long)], dim=1)

    # Case A: Loss computed ONLY on text tokens (m == 1)
    layer.zero_grad()
    out = layer(x, m)
    text_loss = out[:, 8:, :].pow(2).mean()
    text_loss.backward()
    for p in layer.vision_experts.parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0, "Text loss leaked into vision experts!"
    if layer.router.router_v.weight.grad is not None:
        assert layer.router.router_v.weight.grad.abs().max().item() == 0.0
    assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in layer.text_experts.parameters())
    assert layer.shared_expert.A.grad.abs().max().item() > 0

    # Case B: Loss computed ONLY on vision tokens (m == 0)
    layer.zero_grad()
    out = layer(x, m)
    vis_loss = out[:, :8, :].pow(2).mean()
    vis_loss.backward()
    for p in layer.text_experts.parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0, "Vision loss leaked into text experts!"
    if layer.router.router_t.weight.grad is not None:
        assert layer.router.router_t.weight.grad.abs().max().item() == 0.0
    assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in layer.vision_experts.parameters())
    assert layer.shared_expert.A.grad.abs().max().item() > 0
    print("[PASS] Check 2: Exact zero cross-modal gradient leakage (Theorem 2)")


def test_subspace_orthogonality_and_welch_bound():
    torch.manual_seed(123)
    # Feasible regime: N_m * r = 4 * 8 = 32 <= d_in = 64 -> Welch floor = 0, converges near 0
    layer_feas = OrthoEvoLoRAMoELinear(
        nn.Linear(64, 64), num_vision_experts=4, num_text_experts=4, rank=8, top_k=2, training_stage=2
    )
    opt = torch.optim.Adam([p for exp in list(layer_feas.vision_experts) + list(layer_feas.text_experts) for p in [exp.A]], lr=5e-2)
    init_loss = layer_feas.compute_orthogonal_penalty()["l_ortho"].item()
    assert 0.0 <= init_loss <= 1.0
    for _ in range(150):
        opt.zero_grad()
        loss = layer_feas.compute_orthogonal_penalty()["l_ortho"]
        loss.backward()
        opt.step()
    final_stats = layer_feas.compute_orthogonal_penalty()
    final_loss = final_stats["l_ortho"].item()
    assert final_loss < init_loss and final_loss < 1e-4, f"Expected feasible L_ortho < 1e-4, got {final_loss}"

    # Overcomplete regime: M = N_m * r = 4 * 16 = 64 > d_in = 32 -> Welch floor = (64 - 32)/(32*63)
    d_in, N_m, r = 32, 4, 16
    M = N_m * r
    welch_floor = (M - d_in) / float(d_in * (M - 1))
    layer_over = OrthoEvoLoRAMoELinear(
        nn.Linear(d_in, 32), num_vision_experts=N_m, num_text_experts=N_m, rank=r, top_k=2, training_stage=2
    )
    opt2 = torch.optim.Adam([p for exp in list(layer_over.vision_experts) + list(layer_over.text_experts) for p in [exp.A]], lr=5e-2)
    for _ in range(200):
        opt2.zero_grad()
        loss = layer_over.compute_orthogonal_penalty()["l_ortho"]
        assert loss.item() >= welch_floor - 1e-5, f"Violated Welch bound: {loss.item()} < {welch_floor}"
        loss.backward()
        opt2.step()
    over_loss = layer_over.compute_orthogonal_penalty()["l_ortho"].item()
    assert abs(over_loss - welch_floor) < 2e-3, f"Expected convergence near Welch floor {welch_floor}, got {over_loss}"
    print(f"[PASS] Check 3: Subspace orthogonality & Welch bound (feasible={final_loss:.2e}, over={over_loss:.5f} >= {welch_floor:.5f})")


def test_skewed_ratio_load_balancing_and_entropy():
    torch.manual_seed(99)
    layer = OrthoEvoLoRAMoELinear(
        nn.Linear(64, 64), num_vision_experts=4, num_text_experts=4, rank=4, top_k=2, router_type="hybrid"
    )
    # 90% vision tokens, 10% text tokens
    x = torch.randn(10, 20, 64)
    m = torch.cat([torch.zeros(10, 18, dtype=torch.long), torch.ones(10, 2, dtype=torch.long)], dim=1)
    _ = layer(x, m)
    aux = layer.last_aux_dict
    max_h = math.log(4)
    assert 0.0 <= aux["H_v"].item() <= max_h + 1e-5
    assert 0.0 <= aux["H_t"].item() <= max_h + 1e-5
    assert 0.0 <= aux["H_v_norm"].item() <= 1.0 + 1e-5
    assert 0.0 <= aux["H_t_norm"].item() <= 1.0 + 1e-5
    assert aux["l_aux"].item() >= 0.99, f"Unexpectedly low l_aux: {aux['l_aux'].item()}"
    print("[PASS] Check 4: Skewed 9:1 modality load balancing & normalized entropy bounds")


def test_transformer_injection_and_context():
    torch.manual_seed(0)

    class TinySwiGLUBlock(nn.Module):
        def __init__(self, d_model=64, d_ffn=128):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)
            self.up_proj = nn.Linear(d_model, d_ffn, bias=False)
            self.down_proj = nn.Linear(d_ffn, d_model, bias=False)

        def forward(self, x):
            h = self.norm(x)
            return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    model = nn.Sequential(TinySwiGLUBlock(), TinySwiGLUBlock())
    moe_modules, summary = inject_orthoevo_lora_moe(
        model,
        target_module_names=("gate_proj", "up_proj", "down_proj"),
        num_vision_experts=4,
        num_text_experts=4,
        rank=4,
        top_k=2,
        router_type="hybrid",
        init_mode="progressive",
        training_stage=1,
    )
    assert summary["num_wrapped_layers"] == 6
    for m_mod in moe_modules:
        for p in m_mod.base_layer.parameters():
            assert not p.requires_grad, "Base layer must remain frozen"

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    x = torch.randn(2, 12, 64)
    mask = torch.cat([torch.zeros(2, 7, dtype=torch.long), torch.ones(2, 5, dtype=torch.long)], dim=1)

    opt.zero_grad()
    with ModalityMaskContext.use(mask):
        y = model(x)
    losses = collect_moe_losses(moe_modules)
    total_loss = y.pow(2).mean() + 0.01 * losses["l_aux"] + 0.05 * losses["l_ortho"]
    total_loss.backward()
    opt.step()
    step_progressive_evolution(moe_modules)

    set_moe_stage(moe_modules, 2)
    assert all(m_mod.training_stage == 2 for m_mod in moe_modules)
    print(f"[PASS] Check 5: Transformer injection ({summary['num_wrapped_layers']} layers, {summary['trainable_params']:,} trainable params)")


def test_gpu_readiness_and_adapter_roundtrip():
    torch.manual_seed(17)

    # 1. bfloat16 frozen linear + bf16 inputs with FP32 trainable LoRA-MoE params
    base_bf16 = nn.Linear(64, 96, bias=False).to(dtype=torch.bfloat16)
    moe_bf16 = OrthoEvoLoRAMoELinear(
        base_bf16, num_vision_experts=4, num_text_experts=4, rank=4, top_k=2, training_stage=2
    )
    with torch.no_grad():
        for exp in list(moe_bf16.vision_experts) + list(moe_bf16.text_experts) + [moe_bf16.shared_expert]:
            exp.B.normal_(0.0, 0.02)
    x_bf16 = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    mask_short = torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    out_bf16 = moe_bf16(x_bf16, mask_short)
    assert out_bf16.dtype == torch.bfloat16
    losses_bf16 = moe_bf16.compute_orthogonal_penalty()
    (out_bf16.float().pow(2).mean() + 0.05 * losses_bf16["l_ortho"]).backward()
    assert torch.isfinite(moe_bf16.vision_experts[0].A.grad).all()
    assert torch.isfinite(moe_bf16.shared_expert.A.grad).all()

    # 2. LLaVA single-<image> expansion, KV-cache decode (seq_len=1), & beam prefill (B=4)
    x_llava_exp = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    resolved_exp = moe_bf16._resolve_modality_mask(x_llava_exp, mask_short)
    assert resolved_exp.shape == (2, 16)
    assert (resolved_exp[0, 1:10] == 0).all() and (resolved_exp[0, 10:] == 1).all()
    assert (resolved_exp[1] == 1).all()
    x_kv = torch.randn(4, 1, 64, dtype=torch.bfloat16)
    assert moe_bf16._resolve_modality_mask(x_kv, mask_short).shape == (4, 1)
    x_beam_prefill = torch.randn(4, 8, 64, dtype=torch.bfloat16)
    assert moe_bf16._resolve_modality_mask(x_beam_prefill, mask_short).shape == (4, 8)

    # 3. Vision-tower exclusion + single_lora baseline + adapter save/load roundtrip
    class MockMLLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Module()
            self.visual.mlp = nn.Module()
            self.visual.mlp.gate_proj = nn.Linear(64, 128, bias=False)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module()])
            self.model.layers[0].mlp = nn.Module()
            self.model.layers[0].mlp.gate_proj = nn.Linear(64, 128, bias=False)

        def forward(self, x):
            return self.model.layers[0].mlp.gate_proj(x) + 0.1 * self.visual.mlp.gate_proj(x)

    # 3a. single_lora exact count & collect_moe_losses
    m_single = MockMLLM()
    single_mods, single_sum = inject_orthoevo_lora_moe(
        m_single, target_module_names=("gate_proj",), single_lora=True, rank=4, lora_alpha=8.0
    )
    assert isinstance(m_single.visual.mlp.gate_proj, nn.Linear)
    assert isinstance(m_single.model.layers[0].mlp.gate_proj, StandardLoRALinear)
    assert single_sum["trainable_params"] == 4 * (64 + 128)
    s_loss = collect_moe_losses(single_mods)
    assert s_loss["l_ortho"].item() == 0.0 and s_loss["l_aux"].item() == 0.0

    # 3b. Save & load roundtrip parity + fast eval diagnostics off
    m_src = MockMLLM()
    src_cfg = dict(
        target_module_names=["gate_proj"],
        exclude_module_names=["visual", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector", "merger"],
        single_lora=False,
        num_vision_experts=4,
        num_text_experts=4,
        rank=4,
        lora_alpha=8.0,
        top_k=2,
        router_type="hybrid",
        init_mode="progressive",
        beta_bounds=[0.70, 0.89],
        stratified_beta=True,
    )
    src_mods, _ = inject_orthoevo_lora_moe(
        m_src,
        target_module_names=("gate_proj",),
        num_vision_experts=4,
        num_text_experts=4,
        rank=4,
        lora_alpha=8.0,
        top_k=2,
        router_type="hybrid",
        init_mode="progressive",
        training_stage=2,
    )
    assert isinstance(m_src.visual.mlp.gate_proj, nn.Linear), "Visual encoder must be excluded!"
    assert isinstance(m_src.model.layers[0].mlp.gate_proj, OrthoEvoLoRAMoELinear)
    with torch.no_grad():
        for exp in list(src_mods[0].vision_experts) + list(src_mods[0].text_experts) + [src_mods[0].shared_expert]:
            exp.B.normal_(0.0, 0.05)

    m_src.eval()
    m_dst = MockMLLM()
    # Copy exact frozen weights before injecting saved adapter
    m_dst.visual.mlp.gate_proj.weight.data.copy_(m_src.visual.mlp.gate_proj.weight.data)
    m_dst.model.layers[0].mlp.gate_proj.weight.data.copy_(m_src.model.layers[0].mlp.gate_proj.base_layer.weight.data)

    x_test = torch.randn(2, 10, 64)
    mask_test = torch.cat([torch.zeros(2, 4, dtype=torch.long), torch.ones(2, 6, dtype=torch.long)], dim=1)
    with torch.no_grad(), ModalityMaskContext.use(mask_test):
        y_src = m_src(x_test)

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_path = Path(tmpd) / "orthoevo_adapter.pt"
        save_orthoevo_adapter(m_src, src_cfg, ckpt_path)
        dst_mods, loaded_cfg = load_orthoevo_adapter(m_dst, ckpt_path, target_stage=2)
        assert loaded_cfg["rank"] == 4
        m_dst.eval()
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_dst = m_dst(x_test)
        max_diff = (y_src - y_dst).abs().max().item()
        assert max_diff < 1e-6, f"Adapter roundtrip mismatch: max_diff={max_diff}"

        set_moe_collect_diagnostics(dst_mods, False)
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_fast = m_dst(x_test)
        assert (y_dst - y_fast).abs().max().item() < 1e-6
        assert dst_mods[0].last_aux_dict == {}

    print("[PASS] Check 6: GPU bfloat16, vision exclusion, LLaVA/beam expansion, single_lora, & adapter roundtrip")


if __name__ == "__main__":
    test_dual_pool_task_gradient_flow()
    test_zero_cross_modal_gradient_leakage()
    test_subspace_orthogonality_and_welch_bound()
    test_skewed_ratio_load_balancing_and_entropy()
    test_transformer_injection_and_context()
    test_gpu_readiness_and_adapter_roundtrip()
    print("ALL SANITY CHECKS PASSED SUCCESSFULLY!")
