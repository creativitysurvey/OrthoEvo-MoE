import torch
from orthoevo_moe import OrthoEvoMoELayer, ExpertFFN

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Running OrthoEvo-MoE sanity check on: {device}")

B, S, D, D_FFN = 2, 64, 256, 512
dense_ffn = ExpertFFN(D, D_FFN).to(device)
moe = OrthoEvoMoELayer(D, D_FFN, num_experts=8, top_k=2, router_type="explicit").to(device)
moe.init_from_dense_ffn(dense_ffn)

optimizer = torch.optim.AdamW(moe.parameters(), lr=1e-3)
x = torch.randn(B, S, D, device=device)
modality_mask = torch.cat([torch.zeros(B, 32), torch.ones(B, 32)], dim=1).long().to(device)

for step in range(1, 6):
    optimizer.zero_grad()
    out, aux = moe(x, modality_mask)
    l_task = out.pow(2).mean()
    l_total = l_task + 0.01 * aux["l_aux"] + 0.05 * aux["l_ortho"]
    l_total.backward()
    optimizer.step()
    moe.progressive_evolve_step()
    print(
        f"Step {step} | L_total: {l_total.item():.4f} | "
        f"Entropy: {aux['routing_entropy'].item():.4f} nats | "
        f"FrobNorm: {aux['frob_norm'].item():.4f}"
    )
