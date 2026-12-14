import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
import tempfile
import torch.utils.checkpoint as cp

from orthoevo_moe import (
    ModalityMaskContext,
    OrthoEvoLoRAMoELinear,
    StandardLoRALinear,
    collect_moe_losses,
    compute_model_ortho_loss,
    inject_orthoevo_lora_moe,
    load_orthoevo_adapter,
    save_orthoevo_adapter,
    set_moe_aux_grad_scale,
    set_moe_collect_diagnostics,
    set_moe_ortho_in_forward,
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
    m_dst.eval()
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
        assert all(not sub.training for m in dst_mods for sub in m.modules()), (
            "Loaded adapter modules must inherit eval mode without leaving submodules in training=True"
        )
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_dst = m_dst(x_test)
        max_diff = (y_src - y_dst).abs().max().item()
        assert max_diff < 1e-6, f"Adapter roundtrip mismatch: max_diff={max_diff}"

        set_moe_collect_diagnostics(dst_mods, False)
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_fast = m_dst(x_test)
        assert (y_dst - y_fast).abs().max().item() < 1e-6
        assert all(m._eval_cache is not None for m in dst_mods if hasattr(m, "_eval_cache"))
        assert all(m.last_aux_dict == {} for m in dst_mods)

        # 3c. Eval cache hit + KV-cache seq_len=1 fast-path parity + invalidation on .train(True)
        moe_layer = dst_mods[0]
        assert moe_layer._eval_cache is not None and moe_layer.router._eval_cache is not None
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_cached_2 = m_dst(x_test)
        assert (y_fast - y_cached_2).abs().max().item() < 1e-6

        x_kv_test = torch.randn(2, 1, 64)
        set_moe_collect_diagnostics(dst_mods, True)
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_kv_ref = m_dst(x_kv_test)
        set_moe_collect_diagnostics(dst_mods, False)
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_kv_fast = m_dst(x_kv_test)
        assert (y_kv_ref - y_kv_fast).abs().max().item() < 1e-5, (
            f"KV-cache text fast path mismatch: max_diff={(y_kv_ref - y_kv_fast).abs().max().item()}"
        )
        with torch.no_grad():
            y_kv_no_ctx = m_dst(x_kv_test)
        assert (y_kv_ref - y_kv_no_ctx).abs().max().item() < 1e-5

        m_dst.train(True)
        assert moe_layer._eval_cache is None and moe_layer.router._eval_cache is None
        with torch.no_grad():
            moe_layer.shared_expert.B.add_(0.25)
        m_dst.eval()
        with torch.no_grad(), ModalityMaskContext.use(mask_test):
            y_after_update = m_dst(x_test)
        assert (y_after_update - y_cached_2).abs().max().item() > 1e-3, "Eval cache was not invalidated after train update"

    m_single.eval()
    with torch.no_grad():
        x_s = torch.randn(2, 6, 64)
        single_mods[0].expert.B.normal_(0.0, 0.05)
        y_s1 = m_single(x_s)
        assert single_mods[0].expert._eval_cache is not None
        y_s2 = m_single(x_s)
        assert (y_s1 - y_s2).abs().max().item() < 1e-6
        m_single.train(True)
        assert single_mods[0].expert._eval_cache is None
        with torch.no_grad():
            single_mods[0].expert.B.add_(0.25)
        m_single.eval()
        y_s3 = m_single(x_s)
        assert (y_s3 - y_s1).abs().max().item() > 1e-3

    print("[PASS] Check 6: GPU bfloat16, vision exclusion, LLaVA/beam expansion, single_lora, & adapter roundtrip")


def test_gradient_checkpointing_loss_parity():
    class TinyBlock(nn.Module):
        def __init__(self, d_model=48, d_ffn=96):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)
            self.up_proj = nn.Linear(d_model, d_ffn, bias=False)
            self.down_proj = nn.Linear(d_ffn, d_model, bias=False)

        def forward(self, x):
            h = self.norm(x)
            return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    class TwoLayerModel(nn.Module):
        def __init__(self, use_ckpt: bool = False, use_reentrant: bool = False):
            super().__init__()
            self.blocks = nn.ModuleList([TinyBlock(), TinyBlock()])
            self.use_ckpt = use_ckpt
            self.use_reentrant = use_reentrant

        def forward(self, x):
            h = x
            if self.use_ckpt and not h.requires_grad:
                h = h.detach().requires_grad_(True)
            for blk in self.blocks:
                if self.use_ckpt:
                    h = cp.checkpoint(blk, h, use_reentrant=self.use_reentrant)
                else:
                    h = blk(h)
            return h

    alpha_aux = 0.05
    lambda_ortho = 0.12
    grad_accum = 2

    for stage in (1, 2):
        for use_reentrant in (False, True):
            torch.manual_seed(2025)
            m_ref = TwoLayerModel(use_ckpt=False)
            ref_mods, _ = inject_orthoevo_lora_moe(
                m_ref,
                target_module_names=("gate_proj", "up_proj", "down_proj"),
                num_vision_experts=4,
                num_text_experts=4,
                rank=4,
                top_k=2,
                router_type="hybrid",
                init_mode="progressive",
                training_stage=stage,
            )
            with torch.no_grad():
                for mod in ref_mods:
                    for exp in list(mod.vision_experts) + list(mod.text_experts) + [mod.shared_expert]:
                        exp.B.normal_(0.0, 0.04)

            torch.manual_seed(2025)
            m_ckpt = TwoLayerModel(use_ckpt=True, use_reentrant=use_reentrant)
            ckpt_mods, _ = inject_orthoevo_lora_moe(
                m_ckpt,
                target_module_names=("gate_proj", "up_proj", "down_proj"),
                num_vision_experts=4,
                num_text_experts=4,
                rank=4,
                top_k=2,
                router_type="hybrid",
                init_mode="progressive",
                training_stage=stage,
            )
            m_ckpt.load_state_dict(m_ref.state_dict())
            set_moe_aux_grad_scale(ckpt_mods, alpha_aux / float(len(ckpt_mods) * grad_accum))
            set_moe_ortho_in_forward(ckpt_mods, False)

            m_ref.train()
            m_ckpt.train()
            m_ref.zero_grad()
            m_ckpt.zero_grad()

            torch.manual_seed(77)
            micro_batches = [
                (
                    torch.randn(2, 10, 48),
                    torch.cat([torch.zeros(2, 6, dtype=torch.long), torch.ones(2, 4, dtype=torch.long)], dim=1),
                )
                for _ in range(grad_accum)
            ]

            for x_b, mask_b in micro_batches:
                with ModalityMaskContext.use(mask_b):
                    y_ref = m_ref(x_b)
                    ref_losses = collect_moe_losses(ref_mods)
                    total_ref = y_ref.pow(2).mean() + alpha_aux * ref_losses["l_aux"] + lambda_ortho * ref_losses["l_ortho_sum"]
                    (total_ref / grad_accum).backward()

                    y_ckpt = m_ckpt(x_b)
                    ckpt_losses = collect_moe_losses(ckpt_mods)
                    assert not ckpt_losses["l_ortho"].requires_grad, "Forward l_ortho should be disabled when compute_ortho_in_forward=False"
                    (y_ckpt.pow(2).mean() / grad_accum).backward()

            ortho_once = compute_model_ortho_loss(ckpt_mods, include_diagnostics=False)
            assert abs(ortho_once["l_ortho_sum"].item() - len(ckpt_mods) * ortho_once["l_ortho"].item()) < 1e-5
            assert ortho_once["l_ortho_sum"].requires_grad
            (lambda_ortho * ortho_once["l_ortho_sum"]).backward()

            # Check non-zero gradients on evolved A (L_ortho), routers (L_aux), & seed B (L_task)
            assert ckpt_mods[0].vision_experts[1].A.grad is not None and ckpt_mods[0].vision_experts[1].A.grad.abs().max() > 0
            assert ckpt_mods[0].router.router_v.weight.grad is not None and ckpt_mods[0].router.router_v.weight.grad.abs().max() > 0
            assert ckpt_mods[0].router.router_t.weight.grad is not None and ckpt_mods[0].router.router_t.weight.grad.abs().max() > 0
            assert ckpt_mods[0].vision_experts[0].B.grad is not None and ckpt_mods[0].vision_experts[0].B.grad.abs().max() > 0

            max_grad_diff = 0.0
            for (name_r, p_r), (name_c, p_c) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
                if not p_r.requires_grad:
                    continue
                assert (p_r.grad is None) == (p_c.grad is None), f"Grad presence mismatch on {name_r}"
                if p_r.grad is not None:
                    diff = (p_r.grad - p_c.grad).abs().max().item()
                    if diff > max_grad_diff:
                        max_grad_diff = diff
            assert max_grad_diff < 1e-5, (
                f"Grad parity mismatch (stage={stage}, use_reentrant={use_reentrant}): max_diff={max_grad_diff}"
            )

            # Also confirm legacy compute_ortho_in_forward=True keeps l_ortho differentiable under checkpointing
            set_moe_ortho_in_forward(ckpt_mods, True)
            with ModalityMaskContext.use(micro_batches[0][1]):
                _ = m_ckpt(micro_batches[0][0])
                legacy_losses = collect_moe_losses(ckpt_mods)
                assert legacy_losses["l_ortho"].requires_grad and legacy_losses["l_ortho_sum"].requires_grad

    print("[PASS] Check 7: Gradient checkpointing exact parity for L_task + L_aux + L_ortho (Stages 1 & 2, use_reentrant F/T)")


def test_training_and_eval_helpers():
    from PIL import Image
    from eval_and_profile import _extract_lmms_task_score
    from train_mllm_orthoevo import _format_conversations_text, _mask_non_assistant_labels, _normalize_hf_row

    # 1. HF dataset row normalization (OpenAI messages, multi-image rejection, LLaVA conversations)
    img1 = Image.new("RGB", (64, 64), color=(128, 128, 128))
    img2 = Image.new("RGB", (64, 64), color=(64, 64, 64))
    convs_msg, out_im = _normalize_hf_row(
        {
            "images": [img1],
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color?"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Gray."}]},
            ],
        }
    )
    assert len(convs_msg) == 2 and convs_msg[1]["value"] == "Gray." and out_im is not None

    convs_multi, out_multi = _normalize_hf_row(
        {
            "images": [img1, img2],
            "messages": [
                {"role": "user", "content": "Compare"},
                {"role": "assistant", "content": "Different"},
            ],
        }
    )
    assert convs_multi == [] and out_multi is None

    convs_llava, out_llava = _normalize_hf_row(
        {
            "image": img1,
            "conversations": [{"from": "human", "value": "<image>\nHi"}, {"from": "gpt", "value": "Hello"}],
        }
    )
    assert len(convs_llava) == 2 and out_llava is not None

    formatted_llava = _format_conversations_text(
        [{"from": "human", "value": "What color is the bus?"}, {"from": "gpt", "value": "Red."}],
        processor=None,
        is_qwen_vl=False,
        has_image=True,
    )
    assert formatted_llava == "USER: <image>\nWhat color is the bus? ASSISTANT: Red.</s>", (
        f"Unexpected LLaVA prompt format: {formatted_llava!r}"
    )

    # 2. _mask_non_assistant_labels preserves EOS when pad_token_id == eos_token_id via attention_mask
    class MockTokenizer:
        eos_token_id = 2
        pad_token_id = 2

        def encode(self, text, add_special_tokens=False):
            mapping = {
                "\nASSISTANT:": [10, 11],
                "ASSISTANT:": [11],
                "\nUSER:": [10, 12],
                "USER:": [12],
            }
            return mapping.get(text, [])

        def convert_tokens_to_ids(self, tok_str):
            return 2

    tok = MockTokenizer()
    # [USER:, 50, \nASSISTANT:, 60, 61, eos(2), pad(2), pad(2)]
    input_ids = torch.tensor([[12, 50, 10, 11, 60, 61, 2, 2, 2]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    labels = _mask_non_assistant_labels(
        input_ids=input_ids,
        labels=input_ids.clone(),
        tokenizer=tok,
        is_qwen_vl=False,
        image_token_id=999,
        pad_id=2,
        attention_mask=attn_mask,
    )
    expected = [-100, -100, -100, -100, 60, 61, 2, -100, -100]
    assert labels[0].tolist() == expected, f"Expected {expected}, got {labels[0].tolist()}"

    # 2b. SentencePiece whitespace/context delimiter variant matching (Llama-2 / LLaVA-1.5)
    class MockSentencePieceTokenizer:
        eos_token_id = 2
        pad_token_id = 32001

        def encode(self, text, add_special_tokens=False):
            mapping = {
                "x": [921],
                "x?": [921, 29973],
                "x.": [921, 29889],
                # Standalone SentencePiece encodings include leading dummy space 29871 or subword splits
                "\nASSISTANT:": [29871, 13, 22933, 9047, 13566, 29901],
                " ASSISTANT:": [29871, 319, 1799, 9047, 13566, 29901],
                "ASSISTANT:": [319, 1799, 9047, 13566, 29901],
                "x\nASSISTANT:": [921, 13, 22933, 9047, 13566, 29901],
                "x?\nASSISTANT:": [921, 29973, 13, 22933, 9047, 13566, 29901],
                "x.\nASSISTANT:": [921, 29889, 13, 22933, 9047, 13566, 29901],
                "x ASSISTANT:": [921, 319, 1799, 9047, 13566, 29901],
                "x? ASSISTANT:": [921, 29973, 319, 1799, 9047, 13566, 29901],
                "x. ASSISTANT:": [921, 29889, 319, 1799, 9047, 13566, 29901],
                " USER:": [29871, 3148, 1001, 29901],
                "\nUSER:": [29871, 13, 11889, 29901],
                "USER:": [11889, 29901],
                "x USER:": [921, 3148, 1001, 29901],
                "x? USER:": [921, 29973, 3148, 1001, 29901],
                "x. USER:": [921, 29889, 3148, 1001, 29901],
                "x\nUSER:": [921, 13, 11889, 29901],
                "x?\nUSER:": [921, 29973, 13, 11889, 29901],
                "x.\nUSER:": [921, 29889, 13, 11889, 29901],
            }
            return mapping.get(text, [])

    sp_tok = MockSentencePieceTokenizer()
    # Space-separated LLaVA prompt: <s> USER: <image> \n What ? ASSISTANT: Red . </s>
    sp_space = torch.tensor(
        [[1, 3148, 1001, 29901, 32000, 13, 5618, 29973, 319, 1799, 9047, 13566, 29901, 4367, 29889, 2]],
        dtype=torch.long,
    )
    sp_space_labels = _mask_non_assistant_labels(
        input_ids=sp_space,
        labels=sp_space.clone(),
        tokenizer=sp_tok,
        is_qwen_vl=False,
        image_token_id=32000,
        pad_id=32001,
        attention_mask=torch.ones_like(sp_space),
    )
    assert sp_space_labels[0].tolist() == [-100] * 13 + [4367, 29889, 2], (
        f"Space-separated SentencePiece masking failed: {sp_space_labels[0].tolist()}"
    )

    # Legacy newline-separated LLaVA prompt: <s> USER: <image> \n What ? \n ASSISTANT: Red . </s>
    sp_nl = torch.tensor(
        [[1, 3148, 1001, 29901, 32000, 13, 5618, 29973, 13, 22933, 9047, 13566, 29901, 4367, 29889, 2]],
        dtype=torch.long,
    )
    sp_nl_labels = _mask_non_assistant_labels(
        input_ids=sp_nl,
        labels=sp_nl.clone(),
        tokenizer=sp_tok,
        is_qwen_vl=False,
        image_token_id=32000,
        pad_id=32001,
        attention_mask=torch.ones_like(sp_nl),
    )
    assert sp_nl_labels[0].tolist() == [-100] * 13 + [4367, 29889, 2], (
        f"Newline-separated SentencePiece masking failed: {sp_nl_labels[0].tolist()}"
    )

    # Multi-turn SentencePiece conversation: turn 1 answer + USER: turn 2 + turn 2 answer
    sp_multi = torch.tensor(
        [[
            1, 3148, 1001, 29901, 32000, 13, 5618, 29973,
            319, 1799, 9047, 13566, 29901, 4367, 29889, 2,
            3148, 1001, 29901, 5618, 29973,
            319, 1799, 9047, 13566, 29901, 7777, 29889, 2,
        ]],
        dtype=torch.long,
    )
    sp_multi_labels = _mask_non_assistant_labels(
        input_ids=sp_multi,
        labels=sp_multi.clone(),
        tokenizer=sp_tok,
        is_qwen_vl=False,
        image_token_id=32000,
        pad_id=32001,
        attention_mask=torch.ones_like(sp_multi),
    )
    expected_multi = [-100] * 13 + [4367, 29889, 2] + [-100] * 10 + [7777, 29889, 2]
    assert sp_multi_labels[0].tolist() == expected_multi, (
        f"Multi-turn SentencePiece masking failed: {sp_multi_labels[0].tolist()}"
    )

    # 3. _extract_lmms_task_score priority across benchmarks
    assert _extract_lmms_task_score("pope", {"pope_yes_ratio,none": 0.51, "pope_f1_score,none": 0.8723}) == 87.23
    assert _extract_lmms_task_score("mmstar", {"coarse perception,none": 0.71, "average,none": 0.642}) == 64.2
    assert _extract_lmms_task_score("mme", {"mme_perception_score,none": 1523.4, "mme_cognition_score,none": 310.0}) == 1523.4
    assert _extract_lmms_task_score("vqav2_val_lite", {"exact_match,none": 0.7915}) == 79.15
    assert _extract_lmms_task_score("mmbench_en_dev", {"gpt_eval_score,none": 74.8}) == 74.8

    # 4. build_collate_fn slices all sequence tensors (incl. mm_token_type_ids) consistently while preserving image tensors
    from train_mllm_orthoevo import build_collate_fn

    class MockProcessor:
        tokenizer = tok

        def __call__(self, text=None, images=None, return_tensors="pt", padding=True, truncation=False):
            bsz = len(text)
            ids = torch.full((bsz, 1039), 50, dtype=torch.long)
            ids[:, 10:138] = 999
            attn = torch.ones((bsz, 1039), dtype=torch.long)
            mm_types = torch.zeros((bsz, 1039), dtype=torch.long)
            mm_types[:, 10:138] = 1
            return {
                "input_ids": ids,
                "attention_mask": attn,
                "mm_token_type_ids": mm_types,
                "pixel_values": torch.randn(256, 1176),
                "image_grid_thw": torch.tensor([[1, 16, 16], [1, 16, 16]], dtype=torch.long),
            }

    collate = build_collate_fn(MockProcessor(), image_token_id=999, max_length=1024, is_qwen_vl=True)
    collated = collate([{"text": "a", "image": img1}, {"text": "b", "image": img2}])
    assert collated["input_ids"].shape == (2, 1024)
    assert collated["attention_mask"].shape == (2, 1024)
    assert collated["mm_token_type_ids"].shape == (2, 1024)
    assert collated["labels"].shape == (2, 1024)
    assert collated["modality_mask"].shape == (2, 1024)
    assert collated["pixel_values"].shape == (256, 1176)
    assert collated["image_grid_thw"].shape == (2, 3)
    assert int((collated["input_ids"] == 999).sum().item()) == 256

    # 5. _build_lmms_model_args avoids passing unaccepted kwargs when lmms-eval model asserts kwargs == {}
    from eval_and_profile import TASK_TO_METRIC_TAG, _build_lmms_model_args

    assert TASK_TO_METRIC_TAG["scienceqa_img"] == "Sqa"
    assert _extract_lmms_task_score("scienceqa_img", {"exact_match,none": 0.742}) == 74.2
    assert _extract_lmms_task_score("mmstar", {"overall,none": 0.515}) == 51.5

    class StrictLmmsModel:
        def __init__(self, pretrained, max_pixels=401408, **kwargs):
            assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

    strict_args = _build_lmms_model_args(
        StrictLmmsModel, "Qwen/Qwen2-VL-2B-Instruct", "qwen2_vl", bf16=True, max_pixels=401408, num_gpus=1
    )
    assert "pretrained=Qwen/Qwen2-VL-2B-Instruct" in strict_args
    assert "max_pixels=401408" in strict_args
    assert "dtype=" not in strict_args
    print("[PASS] Check 8: HF row normalization, EOS masking, mm_token_type_ids slicing, & lmms-eval args/score helpers")


if __name__ == "__main__":
    test_dual_pool_task_gradient_flow()
    test_zero_cross_modal_gradient_leakage()
    test_subspace_orthogonality_and_welch_bound()
    test_skewed_ratio_load_balancing_and_entropy()
    test_transformer_injection_and_context()
    test_gpu_readiness_and_adapter_roundtrip()
    test_gradient_checkpointing_loss_parity()
    test_training_and_eval_helpers()
    print("ALL SANITY CHECKS PASSED SUCCESSFULLY!")
