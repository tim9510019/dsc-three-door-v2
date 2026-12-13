#!/usr/bin/env python3
"""Smoke, exact-reversibility, reversible-autograd gradient parity, and strict
causality verification for all DSC modules and traditional baselines.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsc_modules import (
    CayleyOrthogonal,
    DualDoorConvNet,
    DualDoorSeqNet,
    DualSectorMLP,
    HouseholderOrthogonal,
    HyperbolicBoost,
    InvolutionDecompLinear,
    StandardMLP,
    StandardResNetCNN,
    StandardTransformer,
    count_parameters,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dev = args.device
    torch.manual_seed(42)

    print(f"=== DSC Module Smoke & Mathematical Fidelity Suite (device={dev}) ===")

    # 1. Orthogonality & Boost exactness
    hh = HouseholderOrthogonal(64, num_reflections=6).to(dev)
    W_hh = hh.materialise_matrix()
    hh_err = (W_hh.T @ W_hh - torch.eye(64, device=dev)).norm().item()
    cay = CayleyOrthogonal(64).to(dev)
    W_cay = cay.weight_matrix()
    cay_err = (W_cay.T @ W_cay - torch.eye(64, device=dev)).norm().item()
    x_test = torch.randn(8, 64, device=dev)
    hh_inv_err = (hh.inverse(hh(x_test)) - x_test).norm().item()
    print(f"  [OK] Householder ortho_err={hh_err:.2e}, inv_err={hh_inv_err:.2e} | Cayley ortho_err={cay_err:.2e}")
    assert hh_err < 1e-5 and cay_err < 1e-5 and hh_inv_err < 1e-5

    boost = HyperbolicBoost(32, theta_max=0.3, init_theta=0.2).to(dev)
    xp, xm = torch.randn(16, 32, device=dev), torch.randn(16, 32, device=dev)
    yp, ym = boost(xp, xm)
    q_in = (xp.pow(2) - xm.pow(2)).sum(dim=-1)
    q_out = (yp.pow(2) - ym.pow(2)).sum(dim=-1)
    q_err = (q_in - q_out).abs().max().item()
    xpr, xmr = boost.inverse(yp, ym)
    b_inv_err = ((xpr - xp).norm() + (xmr - xm).norm()).item()
    print(f"  [OK] HyperbolicBoost Krein Q err={q_err:.2e}, inv_err={b_inv_err:.2e}")
    assert q_err < 1e-4 and b_inv_err < 1e-5

    inv_lin = InvolutionDecompLinear(32).to(dev)
    m_v, m_d = inv_lin.decomposed_weights()
    J = torch.diag(inv_lin.j_diag)
    assert (J @ m_v - m_v @ J).norm().item() < 1e-6
    assert (J @ m_d + m_d @ J).norm().item() < 1e-6
    print("  [OK] InvolutionDecompLinear J-commutation / anti-commutation verified")

    # 1b. DualScaleGatedOdd & ScalePreservingRobustGate (exact scale equivariance + closed-form inverse!)
    from dsc_modules import DualScaleGatedOdd, ScalePreservingRobustGate
    dsg = DualScaleGatedOdd().to(dev)
    x_odd = torch.randn(16, 64, device=dev) * 1e3
    odd_err = (dsg(-x_odd) + dsg(x_odd)).abs().max().item() / (dsg(x_odd).abs().max().item() + 1e-12)
    assert odd_err < 1e-6
    rsg = ScalePreservingRobustGate(mode="rev_asinh", init_kappa=3.5).to(dev)
    # Test 1-homogeneity across 1e5 scale jump AND exact closed-form inverse!
    x_s1 = torch.randn(16, 64, device=dev) * 10.0
    x_s2 = x_s1 * 1e5
    eq_err = (rsg(x_s2) - 1e5 * rsg(x_s1)).norm().item() / (1e5 * rsg(x_s1).norm().item())
    y_rsg = rsg(x_s1)
    x_rec = rsg.inverse(y_rsg)
    rsg_inv_err = (x_rec - x_s1).norm().item() / x_s1.norm().item()
    print(f"  [OK] DualScaleGatedOdd odd_err={odd_err:.2e} | ScalePreservingRobustGate 1-homog_err={eq_err:.2e}, exact_inv_err={rsg_inv_err:.2e}")
    assert eq_err < 1e-5 and rsg_inv_err < 1e-5

    # Test RobustDualSectorStem model & fast_soft_median
    mlp_rob = DualSectorMLP(
        32, 10, hidden_dim=128, depth=6, activation="dual_scale_gate",
        stem_mode="dual_split", scale_mode="fast_soft_median", init_kappa=4.8, robust_every_k=3
    ).to(dev)
    mlp_rob(torch.randn(8, 32, device=dev) * 1e4).pow(2).mean().backward()
    rsg_fast = ScalePreservingRobustGate(mode="soft_tanh", init_kappa=4.8, scale_mode="fast_soft_median").to(dev)
    eq_fast = (rsg_fast(x_s2) - 1e5 * rsg_fast(x_s1)).norm().item() / (1e5 * rsg_fast(x_s1).norm().item())
    assert eq_fast < 1e-5
    print(f"  [OK] fast_soft_median 1-homog_err={eq_fast:.2e} & DualSectorMLP(dual_split, robust_every_k=3) verified")

    # Test 1-Homogeneous DualDoorConvNet (exposure invariance 500x!)
    cnn_hom = DualDoorConvNet(
        3, 10, base_channels=16, stage_depths=(2, 2, 2),
        activation="fast_robust_tanh_spatial", stem_mode="dual_split",
        coupler_type="conv2", homogeneous_mode=True, max_stage_channels=128
    ).to(dev).eval()
    x_im = torch.randn(4, 3, 32, 32, device=dev)
    with torch.no_grad():
        o_im1 = cnn_hom(x_im)
        o_im500 = cnn_hom(x_im * 500.0)
        cnn_hom_err = (o_im500 - 500.0 * o_im1).norm().item() / (500.0 * o_im1.norm().item() + 1e-12)
    assert cnn_hom_err < 1e-4
    print(f"  [OK] Homogeneous DualDoorConvNet 500x exposure equivariance err={cnn_hom_err:.2e}")

    # Test KreinCausalLinearAttention DualDoorSeqNet causality & reversibility!
    seq_krein = DualDoorSeqNet(
        vocab_size=64, d_model=128, depth=4, activation="scale_eq_odd",
        mixer_type="krein_linear_attn", n_heads=4, robust_stem=True
    ).to(dev)
    tok_k = torch.randint(0, 64, (4, 32), device=dev)
    tok_kp = tok_k.clone()
    tok_kp[:, 16:] = (tok_kp[:, 16:] + 1) % 64
    with torch.no_grad():
        ok1 = seq_krein(tok_k)
        ok2 = seq_krein(tok_kp)
        k_leak = (ok1[:, :16, :] - ok2[:, :16, :]).abs().max().item()
        pk0, ck0 = seq_krein.stem_gate(seq_krein.embed(tok_k))
        pkL, ckL = seq_krein.backbone(pk0, ck0)
        pkr, ckr = seq_krein.backbone.inverse(pkL, ckL)
        k_inv_err = ((pkr - pk0).norm() + (ckr - ck0).norm()).item() / ((pk0.norm() + ck0.norm()).item() + 1e-12)
    seq_krein(tok_k).pow(2).mean().backward()
    assert k_leak == 0.0 and k_inv_err < 1e-5
    print(f"  [OK] KreinCausalLinearAttention DualDoorSeqNet causality_leak={k_leak:.2e}, inv_rel={k_inv_err:.2e}")

    # 2. DualSectorMLP vs StandardMLP + Exact Reversibility + Reversible Backprop Gradient Parity
    mlp_dsc = DualSectorMLP(32, 10, hidden_dim=128, depth=8, ortho_mode="householder", reversible_backprop=False).to(dev)
    mlp_dsc_rev = DualSectorMLP(32, 10, hidden_dim=128, depth=8, ortho_mode="householder", reversible_backprop=True).to(dev)
    mlp_dsc_rev.load_state_dict(mlp_dsc.state_dict())
    mlp_std = StandardMLP(32, 10, hidden_dim=128, depth=6, norm="layernorm").to(dev)

    x_fc = torch.randn(16, 32, device=dev)
    # Backbone exact reversibility
    h0 = mlp_dsc.stem(x_fc)
    p0, c0 = torch.chunk(h0, 2, dim=-1)
    pL, cL = mlp_dsc.backbone(p0, c0)
    pr, cr = mlp_dsc.backbone.inverse(pL, cL)
    fc_inv_err = ((pr - p0).norm() + (cr - c0).norm()).item() / ((p0.norm() + c0.norm()).item() + 1e-12)
    # Gradient parity: standard autograd vs O(1)-memory ReversibleSequential
    y1 = mlp_dsc(x_fc)
    y1.pow(2).mean().backward()
    y2 = mlp_dsc_rev(x_fc)
    y2.pow(2).mean().backward()
    g1 = torch.cat([p.grad.flatten() for p in mlp_dsc.parameters() if p.grad is not None])
    g2 = torch.cat([p.grad.flatten() for p in mlp_dsc_rev.parameters() if p.grad is not None])
    grad_cos = F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item()
    grad_rel = (g1 - g2).norm().item() / (g1.norm().item() + 1e-12)
    y_std = mlp_std(x_fc)
    y_std.pow(2).mean().backward()
    print(
        f"  [OK] DualSectorMLP params={count_parameters(mlp_dsc):,} | inv_rel_err={fc_inv_err:.2e} | "
        f"rev_autograd grad_cos={grad_cos:.7f}, grad_rel_err={grad_rel:.2e} | StandardMLP params={count_parameters(mlp_std):,}"
    )
    assert fc_inv_err < 1e-5 and grad_cos > 0.99999

    # 3. DualDoorConvNet vs StandardResNetCNN
    cnn_dsc = DualDoorConvNet(3, 10, base_channels=16, stage_depths=(2, 2, 2)).to(dev)
    cnn_std = StandardResNetCNN(3, 10, base_channels=32, stage_depths=(2, 2, 2)).to(dev)
    x_img = torch.randn(4, 3, 32, 32, device=dev)
    # Stage-0 reversibility
    h_img = cnn_dsc.stem(x_img)
    pi0, ci0 = torch.chunk(h_img, 2, dim=1)
    pi1, ci1 = cnn_dsc.stages[0](pi0, ci0)
    pir, cir = cnn_dsc.stages[0].inverse(pi1, ci1)
    cnn_inv_err = ((pir - pi0).norm() + (cir - ci0).norm()).item() / (pi0.norm() + ci0.norm()).item()
    out_cnn = cnn_dsc(x_img)
    out_cnn.pow(2).mean().backward()
    out_res = cnn_std(x_img)
    out_res.pow(2).mean().backward()
    print(
        f"  [OK] DualDoorConvNet params={count_parameters(cnn_dsc):,} | stage0_inv_rel={cnn_inv_err:.2e} | "
        f"StandardResNetCNN params={count_parameters(cnn_std):,}"
    )
    assert cnn_inv_err < 1e-5

    # 4. DualDoorSeqNet vs StandardTransformer + Strict Causality Check
    seq_dsc = DualDoorSeqNet(vocab_size=64, d_model=128, depth=4, use_causal_kv=True).to(dev)
    seq_std = StandardTransformer(vocab_size=64, d_model=128, depth=4, n_heads=4).to(dev)
    tok = torch.randint(0, 64, (4, 32), device=dev)
    # Reversibility
    h_seq = seq_dsc.embed(tok)
    ps0, cs0 = torch.chunk(h_seq, 2, dim=-1)
    psL, csL = seq_dsc.backbone(ps0, cs0)
    psr, csr = seq_dsc.backbone.inverse(psL, csL)
    seq_inv_err = ((psr - ps0).norm() + (csr - cs0).norm()).item() / (ps0.norm() + cs0.norm()).item()
    # Strict causality: modify token at t=16, ensure outputs at t < 16 are IDENTICAL
    tok_pert = tok.clone()
    tok_pert[:, 16:] = (tok_pert[:, 16:] + 1) % 64
    with torch.no_grad():
        o1 = seq_dsc(tok)
        o2 = seq_dsc(tok_pert)
        causality_leak = (o1[:, :16, :] - o2[:, :16, :]).abs().max().item()
    seq_dsc(tok).pow(2).mean().backward()
    seq_std(tok).pow(2).mean().backward()
    print(
        f"  [OK] DualDoorSeqNet params={count_parameters(seq_dsc):,} | inv_rel={seq_inv_err:.2e} | "
        f"causality_leak={causality_leak:.2e} | StandardTransformer params={count_parameters(seq_std):,}"
    )
    assert seq_inv_err < 1e-5 and causality_leak == 0.0

    print("\nALL MODULE SMOKE, REVERSIBILITY, GRADIENT & CAUSALITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
