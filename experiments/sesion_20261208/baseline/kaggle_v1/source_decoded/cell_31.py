# ── Figure 10 · adduct-aware neutral-mass ExtLib2 overlay simulation (Tufte Style #FFFFF8) ──
def _sim_extlib_adduct(n_queries=1200, seed=42):
    rng = np.random.default_rng(seed)
    adduct_deltas = {
        '[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
        '[M+NH4]+': 18.033823, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201,
        '[M+CHO2]-': 44.998201, '[M+Cl]-': 34.969402, '[M-H2O+H]+': -17.003289, '[M+CH3COO]-': 59.013851,
    }
    pos_c = {'[M+H]+', '[M+NH4]+', '[M-H2O+H]+'}
    neg_c = {'[M-H]-', '[M+CH2O2-H]-', '[M+HCOO]-', '[M+CHO2]-', '[M+CH3COO]-'}
    def compat(qa, ra):
        if qa and ra and qa == ra:
            return True
        if qa in pos_c and ra in pos_c:
            return True
        if qa in neg_c and ra in neg_c:
            return True
        return False

    pool = [('[M+H]+', 1, 0.44), ('[M+NH4]+', 1, 0.14), ('[M-H2O+H]+', 1, 0.10), ('[M-H]-', -1, 0.20), ('[M+HCOO]-', -1, 0.12)]
    a_names = [a[0] for a in pool]
    a_modes = {a[0]: a[1] for a in pool}
    a_probs = np.array([a[2] for a in pool])

    qs, cands, truth, lmax, mass_tbl, refs_ab, refs_abc = {}, {}, {}, {}, {}, [], []
    _k14 = lambda s: s.split('|', 1)[0]

    for idx in range(n_queries):
        mid = f'q_{idx}'
        true_nm = float(rng.uniform(220.0, 580.0))
        adduct = str(rng.choice(a_names, p=a_probs))
        mode = a_modes[adduct]
        prec = true_nm + adduct_deltas[adduct]
        t_list, t_ref = f'K{idx}|t0', f'K{idx}|t1'
        truth[mid] = t_list
        mass_tbl[t_list] = true_nm
        mass_tbl[t_ref] = true_nm

        pos = int(min(24, rng.geometric(0.32) - 1))
        decoys = [f'D{idx}_{d}|t0' for d in range(24)]
        for ds in decoys:
            mass_tbl[ds] = true_nm + float(rng.normal(0.0, 1.5)) * true_nm * 1e-6
        cands[mid] = (decoys[:pos] + [t_list] + decoys[pos:])[:25]
        lmax[mid] = float(rng.uniform(0.91, 0.98)) if rng.random() < 0.20 else float(rng.uniform(0.35, 0.85))

        q_mz = np.sort(rng.uniform(70.0, prec - 5.0, size=8))
        q_it = rng.uniform(0.2, 1.0, size=8)
        qs[mid] = [dict(mz=q_mz, it=q_it, prec=prec, nm=true_nm, mode=mode, adduct=adduct)]

        in_ab = rng.random() < 0.60
        in_c = (not in_ab) and (rng.random() < 0.55)
        ref_ad = '[M+H]+' if mode == 1 else '[M-H]-'
        ref_prec = true_nm + adduct_deltas[ref_ad]
        n_shared = int(rng.choice([3, 4, 5, 6], p=[0.18, 0.30, 0.30, 0.22]))
        r_mz = q_mz.copy()
        if n_shared < 8:
            r_mz[n_shared:] += 0.25
        r_it = q_it.copy()
        if rng.random() < 0.22:
            r_it[0] *= 3.5
        if in_ab or in_c:
            rec = dict(mode=mode, prec=ref_prec, nm=true_nm, adduct=ref_ad, mz=r_mz, it=r_it, smiles=t_ref)
            if in_ab:
                refs_ab.append(rec)
            refs_abc.append(rec)
        if rng.random() < 0.06:
            bad = f'BADMASS_{idx}|t0'
            mass_tbl[bad] = true_nm * (1.0 + 35e-6)
            drec = dict(mode=mode, prec=prec + 0.0005, nm=true_nm + 0.0005, adduct=adduct, mz=q_mz.copy(), it=q_it.copy() * 1.05, smiles=bad)
            refs_ab.append(drec); refs_abc.append(drec)

    def _mrr(preds):
        vals = []
        for m, lst in preds.items():
            tk = _k14(truth[m])
            rr = 0.0
            for r_idx, s in enumerate(lst[:25], 1):
                if _k14(s) == tk:
                    rr = 1.0 / r_idx
                    break
            vals.append(rr)
        return float(np.mean(vals))

    def _cos(qm, qi, rm, ri):
        qa = np.sqrt(qi) / (np.linalg.norm(np.sqrt(qi)) + 1e-12)
        ra = np.sqrt(ri) / (np.linalg.norm(np.sqrt(ri)) + 1e-12)
        j0, j1 = np.searchsorted(rm, qm - 0.015, 'left'), np.searchsorted(rm, qm + 0.015, 'right')
        pairs = sorted([(float(qa[i] * ra[j]), i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])], reverse=True)
        ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in pairs:
            if i not in ui and j not in uj:
                ui.add(i); uj.add(j); s += v; n += 1
        return float(min(1.0, s)), n

    def _legacy(refs):
        sr = sorted(refs, key=lambda r: r['prec'])
        pa = np.array([r['prec'] for r in sr])
        out = {}
        for m, smis in cands.items():
            if lmax[m] >= 0.90:
                out[m] = list(smis); continue
            q = qs[m][0]
            tol = q['prec'] * 10e-6 + 0.002
            lo, hi = np.searchsorted(pa, q['prec'] - tol, 'left'), np.searchsorted(pa, q['prec'] + tol, 'right')
            bc, bs = 0.0, None
            for ri in range(lo, hi):
                rf = sr[ri]
                if rf['mode'] != q['mode']:
                    continue
                c, n = _cos(q['mz'], q['it'], rf['mz'], rf['it'])
                if n >= 4 and c > bc:
                    bc, bs = c, rf['smiles']
            if bs is not None and bc >= 0.80:
                out[m] = ([bs] + [s for s in smis if s != bs])[:25]
            else:
                out[m] = list(smis)
        return _mrr(out)

    def _adduct(refs, tau):
        sr = sorted(refs, key=lambda r: r['nm'])
        na = np.array([r['nm'] for r in sr])
        out = {}
        for m, smis in cands.items():
            if lmax[m] >= 0.90:
                out[m] = list(smis); continue
            q = qs[m][0]
            tol = q['nm'] * 12e-6 + 0.002
            lo, hi = np.searchsorted(na, q['nm'] - tol, 'left'), np.searchsorted(na, q['nm'] + tol, 'right')
            bc, bs = 0.0, None
            for ri in range(lo, hi):
                rf = sr[ri]
                if rf['mode'] != q['mode'] or not compat(q['adduct'], rf['adduct']):
                    continue
                c, n = _cos(q['mz'], q['it'], rf['mz'], rf['it'])
                if n >= 3 and c > bc:
                    bc, bs = c, rf['smiles']
            if bs is not None and bc >= tau and abs(mass_tbl[bs] - q['nm']) / q['nm'] <= 15e-6:
                mk, ck = _k14(bs), [_k14(s) for s in smis]
                if ck[0] == mk:
                    out[m] = smis[:25]
                elif mk in ck[1:]:
                    idx_h = ck.index(mk)
                    out[m] = ([smis[idx_h], smis[0]] + [s for i, s in enumerate(smis[1:], 1) if i != idx_h])[:25]
                else:
                    out[m] = ([bs, smis[0]] + [s for s, k in zip(smis[1:], ck[1:]) if k != mk])[:25]
            else:
                out[m] = list(smis)
        return _mrr(out)

    prim = _mrr(cands)
    leg = _legacy(refs_ab)
    ab = _adduct(refs_ab, 0.78)
    taus = [0.72, 0.75, 0.78, 0.80, 0.84, 0.88]
    curve = {t: _adduct(refs_abc, t) for t in taus}
    return prim, leg, ab, curve

if SHOW:
    _p_m, _l_m, _ab_m, _tc = _sim_extlib_adduct()
    _ts = sorted(_tc)
    _vs = [_tc[t] for t in _ts]
    _m78 = _tc[0.78]
    fig, ax = plt.subplots(figsize=(9.2, 3.8), facecolor=TUFTE_PAPER)
    ax.plot(_ts, _vs, color=BLUE, lw=1.7, marker='o', ms=4.5)
    ax.plot([0.78], [_m78], 'o', color=MAGENTA, ms=7.0)
    ax.axhline(_l_m, color=MUTED, ls='--', lw=1.0)
    ax.axhline(_p_m, color=INK, ls=':', lw=1.0)
    ax.annotate(f'adduct-aware A+B+C (tau=0.78, K=3): {_m78:.4f}', (0.78, _m78),
                xytext=(12, 8), textcoords='offset points', color=MAGENTA, fontsize=9.5)
    ax.text(_ts[-1], _l_m - 0.0035, f'legacy precursor A+B (tau=0.80, K=4): {_l_m:.4f}',
            ha='right', va='top', color=MUTED, fontsize=9.0)
    ax.text(_ts[-1], _p_m + 0.0045, f'primary only: {_p_m:.4f}',
            ha='right', va='bottom', color=INK, fontsize=9.0)
    ax.set_xlabel('external library cosine threshold (EXTLIB_TAU)')
    ax.set_ylabel('simulated MRR@25')
    ax.set_title('Neutral-mass adduct alignment + ExtLib2 lifts simulated MRR@25', loc='left', pad=12)
    ymin = min(min(_vs), _l_m, _p_m) - 0.022
    ymax = max(_vs) + 0.024
    ax.set_ylim(ymin, ymax)
    style_tufte_ax(ax, x_bounds=(min(_ts), max(_ts)), y_bounds=(ymin + 0.006, ymax - 0.006))
    fig.tight_layout()
    plt.show()
