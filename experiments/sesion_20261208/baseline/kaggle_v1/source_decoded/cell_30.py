# ── Figure 9 · Omni-Adduct N-1c network & timsTOF Mass Guard simulation (Tufte Style #FFFFF8) ────
def _sim_omni_network_synergy(n_clusters=240, csize=5, n_cands=25, seed=42):
    rng = np.random.default_rng(seed)
    adducts = ('[M+H]+', '[M-H]-', '[M+NH4]+', '[M+Na]+', '[M+HCOO]-', '[M-H2O+H]+')
    probs = np.array([0.44, 0.24, 0.12, 0.08, 0.07, 0.05])
    fps, cands, truth, lib_max, mol_ad, ppm_map = {}, {}, {}, {}, {}, {}
    edges_prot, edges_omni = {}, {}
    for cl in range(n_clusters):
        core = rng.random(128) < 0.35
        cl_ad = str(rng.choice(adducts, p=probs))
        mols = [f'm_{cl}_{k}' for k in range(csize)]
        for k, m in enumerate(mols):
            mol_ad[m] = cl_ad if rng.random() < 0.85 else '[M+H]+'
            tid = f'true_{m}'
            fps[tid] = np.logical_xor(core, rng.random(128) < 0.08)
            truth[m] = tid
            m_ppm = {tid: float(rng.normal(-1.5, 1.0))}
            decoys = []
            for d in range(n_cands - 1):
                off_mass = d < 3 and rng.random() < 0.22
                xor_p = 0.06 if off_mass else (0.25 if d < 5 else 0.35)
                did = f'dec_{m}_{d}'
                fps[did] = np.logical_xor(core, rng.random(128) < xor_p)
                if off_mass:
                    m_ppm[did] = float(-1.5 + (-1.0 if rng.random() < 0.5 else 1.0) * rng.uniform(5.5, 9.0))
                else:
                    m_ppm[did] = float(rng.normal(-1.5, 1.2))
                decoys.append(did)
            ppm_map[m] = m_ppm
            if k == 0:
                lib_max[m] = float(rng.uniform(0.91, 0.99))
                pos = 0 if rng.random() < 0.85 else 1
            else:
                lib_max[m] = float(rng.uniform(0.30, 0.78))
                pos = int(min(n_cands - 1, rng.geometric(0.35) - 1))
            lst = (decoys[:pos] + [tid] + decoys[pos:])[:n_cands]
            if lib_max[m] < 0.90 and len(lst) >= 2 and abs(m_ppm.get(lst[0], -1.5) - (-1.5)) > 5.0:
                for r in lst[1:3]:
                    if abs(m_ppm.get(r, -1.5) - (-1.5)) <= 3.0:
                        lst = [r] + [x for x in lst if x != r]
                        break
            cands[m] = lst
        for i in range(csize):
            for j in range(i + 1, csize):
                if mol_ad[mols[i]] == mol_ad[mols[j]] and rng.random() < 0.75:
                    w = float(rng.uniform(0.62, 0.92))
                    edges_omni.setdefault(mols[i], []).append((mols[j], w))
                    edges_omni.setdefault(mols[j], []).append((mols[i], w))
                    if mol_ad[mols[i]] in ('[M+H]+', '[M-H]-'):
                        edges_prot.setdefault(mols[i], []).append((mols[j], w))
                        edges_prot.setdefault(mols[j], []).append((mols[i], w))

    def _tan(a, b):
        u = int(np.logical_or(a, b).sum())
        return float(np.logical_and(a, b).sum() / u) if u else 0.0

    def _run(edges, lam, use_guard):
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        mrrs = []
        for m, lst in cands.items():
            nb = edges.get(m, [])
            if not nb or len(lst) <= 1:
                nl = lst
            else:
                base = -np.log(np.arange(1, len(lst) + 1))
                N = np.zeros(len(lst))
                for b, w in nb:
                    lb = cands[b][:5]
                    p = 1.0 / np.arange(1, len(lb) + 1)
                    p /= p.sum()
                    ew = (w ** 4) * (1.0 + lib_max[b])
                    for i, ci in enumerate(lst):
                        N[i] += ew * sum(pp * _tan(fps[ci], fps[cj]) for cj, pp in zip(lb, p))
                if lib_max[m] >= 0.90:
                    o = np.argsort(-(z(base[1:]) + lam * z(N[1:])), kind='mergesort')
                    nl = [lst[0]] + [lst[1 + i] for i in o]
                else:
                    o = np.argsort(-(z(base) + lam * z(N)), kind='mergesort')
                    nl = [lst[i] for i in o]
                    if use_guard and abs(ppm_map[m].get(nl[0], -1.5) - (-1.5)) > 5.0:
                        for r in nl[1:3]:
                            if abs(ppm_map[m].get(r, -1.5) - (-1.5)) <= 3.0:
                                nl = [r] + [x for x in nl if x != r]
                                break
            mrrs.append(1.0 / (nl.index(truth[m]) + 1))
        return float(np.mean(mrrs))

    prim = float(np.mean([1.0 / (cands[m].index(truth[m]) + 1) for m in cands]))
    lams = [0.15, 0.25, 0.28, 0.35]
    p_curve = {lam: _run(edges_prot, lam, False) for lam in lams}
    o_curve = {lam: _run(edges_omni, lam, True) for lam in lams}
    return prim, p_curve, o_curve, len(edges_prot), len(edges_omni), len(cands)

if SHOW:
    _prim, _p_curve, _o_curve, _n_prot, _n_omni, _n_tot = _sim_omni_network_synergy()
    _lams = sorted(_o_curve)
    _p_vals = [_p_curve[l] for l in _lams]
    _o_vals = [_o_curve[l] for l in _lams]
    fig, ax = plt.subplots(figsize=(9.2, 3.6), facecolor=TUFTE_PAPER)
    ax.plot(_lams, _p_vals, color=MUTED, lw=1.4, ls='--', marker='s', ms=4.0)
    ax.plot(_lams, _o_vals, color=BLUE, lw=1.8, marker='o', ms=4.5)
    ax.plot([0.35], [_o_curve[0.35]], 'o', color=MAGENTA, ms=7.2)
    ax.axhline(_prim, color=MUTED, ls=':', lw=1.0)
    ax.annotate(f'omni + guard: {_o_curve[0.35]:.4f}', (0.35, _o_curve[0.35]),
                xytext=(8, 0), textcoords='offset points', ha='left', va='center', color=MAGENTA, fontsize=9.2)
    ax.annotate(f'protonated-only: {_p_curve[0.35]:.4f}', (0.35, _p_curve[0.35]),
                xytext=(8, 0), textcoords='offset points', ha='left', va='center', color=MUTED, fontsize=9.0)
    ax.text(_lams[0], _prim + 0.001, f'primary + v8 mass: {_prim:.4f}', ha='left', va='bottom', color=MUTED, fontsize=8.8)
    ax.set_xlabel('network blend weight (N1C_LAM)')
    ax.set_ylabel('simulated MRR@25')
    ax.set_title(f'Omni-Adduct N-1c lifts network coverage from {100*_n_prot/_n_tot:.0f}% to {100*_n_omni/_n_tot:.0f}%', loc='left', pad=14)
    ax.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35])
    style_tufte_ax(ax, x_bounds=(min(_lams), max(_lams)), y_bounds=(min(_prim, min(_p_vals)) - 0.004, max(_o_vals) + 0.008))
    ax.set_xlim(min(_lams) - 0.01, max(_lams) + 0.085)
    fig.tight_layout()
    plt.show()