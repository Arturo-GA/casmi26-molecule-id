# ── Figure 8 · selective Rank-1 margin gating vs unconditional blend and RRF (Tufte Style #FFFFF8) ──
def _z1d(x):
    s = np.std(x)
    return (x - np.mean(x)) / s if s > 1e-12 else np.zeros_like(x)

def _sim_rank1_gate(n_queries=4000, n_cands=25, sec_weight=0.30, seed=42):
    rng = np.random.default_rng(seed)
    qs = []
    for _ in range(n_queries):
        s1 = rng.normal(0.0, 0.8, size=n_cands)
        s1[0] += 2.3 if rng.random() < 0.60 else 0.7
        s2 = rng.normal(0.0, 1.0, size=n_cands)
        s2[0] += 0.55
        qs.append((s1, s2))
    gms = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    curve, flips = {}, {}
    m_prim, m_u, ug, ub = [], [], 0, 0
    for s1, s2 in qs:
        z1, z2 = _z1d(s1), _z1d(s2)
        rp = np.argsort(-z1, kind="mergesort")
        m_prim.append(1.0 / (int(np.where(rp == 0)[0][0]) + 1))
        ru = np.argsort(-((1 - sec_weight) * z1 + sec_weight * z2), kind="mergesort")
        m_u.append(1.0 / (int(np.where(ru == 0)[0][0]) + 1))
        if ru[0] != rp[0]:
            ug += int(ru[0] == 0); ub += int(rp[0] == 0)
    for gm in gms:
        mg, g, b = [], 0, 0
        for s1, s2 in qs:
            z1, z2 = _z1d(s1), _z1d(s2)
            rp = np.argsort(-z1, kind="mergesort")
            rg = np.argsort(-((1 - sec_weight) * z1 + sec_weight * z2), kind="mergesort")
            if (z1[rp[0]] - z1[rp[1]]) >= gm and rg[0] != rp[0]:
                rg = np.concatenate(([rp[0]], rg[rg != rp[0]]))
            mg.append(1.0 / (int(np.where(rg == 0)[0][0]) + 1))
            if rg[0] != rp[0]:
                g += int(rg[0] == 0); b += int(rp[0] == 0)
        curve[gm] = float(np.mean(mg)); flips[gm] = (g, b)
    return float(np.mean(m_prim)), float(np.mean(m_u)), (ug, ub), curve, flips

p_mrr, u_mrr, (ug, ub), gm_curve, gm_flips = _sim_rank1_gate()
best_gm = max(gm_curve, key=gm_curve.get)
bg, bb = gm_flips[best_gm]
print(f"Primary MRR@25: {p_mrr:.4f} | Uncond blend: {u_mrr:.4f} ({ug}/{ub}) | Gated({best_gm}): {gm_curve[best_gm]:.4f} ({bg}/{bb})")
