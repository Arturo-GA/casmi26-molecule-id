"""GEN-INSERT: score the gated insertion of one generated structure (PROTOCOL.txt, sections REGLAS, METRICAS, CRITERIO).

    .venv/Scripts/python.exe -I -X utf8 experiments/gen_insert_20261123/score.py [R] [E]
Reads private/lists_<P>.parquet and private/formulas_<P>.parquet (prep.py), the generator output
results/gen_out_<P>_*.jsonl (pod; no labels there), the MIST probabilities of mist_ft_20261123 and the labels kept on
this PC. Scenarios: 'real' = the list as the pipeline wrote it; 'sim' = class-3 simulation, the answer removed from
the list (lists that never had it stay as they are). The leader is never touched.
Writes results/score_<P>_<ARM>.json. Partial generator output is accepted (rows missing = no generated candidate).
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FB = ROOT / 'experiments' / 'frigid_bench_20261123'
MF = ROOT / 'experiments' / 'mist_ft_20261123'
RP = ROOT / 'experiments' / 'r10b_external_np_0501'
sys.path.insert(0, str(FB))
from mist_rank_score import cand  # noqa: E402

RNG = np.random.default_rng(20261123)
TAUS = (None, 0.5, 0.6, 0.7, 0.8)
MARGINS = (None, 0.0, 0.05, 0.1)
W_TAIL, W_ABSENT = 0.10, 0.40
_C = {}


def cand_c(s):
    if s not in _C:
        _C[s] = cand(s)
    return _C[s]


def load_gen(panel):
    g = {}
    for p in sorted(glob.glob(str(HERE / 'results' / f'gen_out_{panel}_*.jsonl'))):
        for l in Path(p).read_text().splitlines():
            try:
                j = json.loads(l)
            except Exception:
                continue
            arm, f = j['variant'].split('|')[:2]
            g[(j['molecule_id'], arm, f)] = j
    return g


def ranked(rec, b, order='sim'):
    """Formula-consistent structures sampled within the first b batches, best first: (tanimoto, count, smiles, key).
    order 'sim' = similarity to the input fingerprint, then frequency; 'freq' = frequency, then similarity."""
    c = []
    for smi, _, tani, ok, key, bc in rec['preds']:
        cb = sum(n for bi, n in bc if bi < b)
        if cb > 0 and ok:
            c.append((tani, cb, smi, key))
    c.sort(key=(lambda x: (-x[0], -x[1])) if order == 'sim' else (lambda x: (-x[1], -x[0])))
    return c


def cos(p, nrm, on):
    return float(p[on].sum() / max(nrm * np.sqrt(len(on)), 1e-9)) if len(on) else float('nan')


def rr_after(n, t, exists, gate, j, is_truth, variant, where=1):
    """Reciprocal rank after the rule. n candidates, truth index t (None = absent), generated candidate g: exists,
    index j in the list (None = new), is_truth. Returns (rr, action) with action 0 none, 1 inserted, 2 promoted."""
    base = 0.0 if t is None else 1.0 / (t + 1)
    if not exists or not gate:
        return base, 0
    w = min(where, n)
    if j is None:
        pos = []
        if is_truth:
            pos.append(w)
        if t is not None:
            pos.append(t if t < w else t + 1)
        if not pos or min(pos) >= 25:
            return 0.0, 1
        return 1.0 / (min(pos) + 1), 1
    if variant != 'P' or j <= w:
        return base, 0
    if t is None:
        return 0.0, 2
    nt = w if t == j else (t + 1 if w <= t < j else t)
    return 1.0 / (nt + 1), 2


def boot_mean(x, idx):
    return np.nanmean(x[idx], axis=1)


def run(panel, arm, lists, mk, tp, truth_keys, forms, strata, split):
    """lists: mol -> [smiles]; mk: mol -> [pipeline key per candidate]; tp: mol -> truth index or None;
    truth_keys: mol -> set; forms: DataFrame indexed by molecule; strata: name -> bool array over sorted mols."""
    mols = sorted(lists)
    z = np.load(MF / 'results' / 'fp' / f'fp_{panel}_{arm}.npz')
    pos = {(m, t): i for i, (m, t) in enumerate(zip(z['molecule_id'], z['tag'])) if z['ok'][i]}
    P = z['p_spec']
    gen = load_gen(panel)
    have = sum(1 for k in gen if k[1] == arm)
    print(f'\n################ panel {panel}, arm {arm}: lists {len(mols)} | generator rows at hand {have}')

    # per molecule: MIST score of every candidate (own formula), keys
    S, IK = {}, {}
    pc = {}
    for m in mols:
        sc, ik = np.full(len(lists[m]), np.nan), []
        for k, s in enumerate(lists[m]):
            f, on, key = cand_c(s)
            ik.append(key)
            if f is None or (m, f) not in pos:
                continue
            if (m, f) not in pc:
                p = P[pos[(m, f)]].astype(np.float32)
                pc[(m, f)] = (p, float(np.linalg.norm(p)))
            sc[k] = cos(*pc[(m, f)], on)
        S[m], IK[m] = sc, ik

    def g_of(m, f, b, scen, order='sim'):
        """Generated candidate for molecule m with formula f and b batches, against the real or the simulated list."""
        rec = gen.get((m, arm, f)) if isinstance(f, str) and f else None
        if rec is None:
            return None
        c = ranked(rec, b, order)
        if not c:
            return dict(exists=False)
        tani, cnt, smi, key = c[0]
        t = tp[m]
        keep = [i for i in range(len(lists[m])) if not (scen == 'sim' and i == t)]
        keys = [(IK[m][i], mk[m][i]) for i in keep]
        j = next((q for q, (a, _) in enumerate(keys) if key == a), None)      # identity as the notebook cell can compute it: RDKit InChIKey first block
        _, on, _ = cand_c(smi)
        gm = cos(*pc[(m, f)], on) if (m, f) in pc and on is not None else float('nan')
        sc = S[m][keep][:10]
        best = float(np.nanmax(sc)) if np.isfinite(sc).any() else float('nan')
        heavy = sum(int(n) if n else 1 for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f) if el != 'H')      # g has the requested formula
        return dict(exists=True, tani=tani, key=key, j=j, is_truth=key in truth_keys[m], mist=gm, best=best, n=len(keep), smiles=smi, heavy=heavy)

    # ---- generator alone
    res = dict(generator={}, rules={})
    for label, col in (('true formula (oracle)', 'FT'), ('leader formula F1', 'F1'), ('voted formula F2', 'F2'), ('leader formula, answer removed F1s', 'F1s')):
        for b in (1, 2):
            n = first = anyw = rows = first_f = 0
            for m in mols:
                f = forms.loc[m, col]
                n += 1
                rec = gen.get((m, arm, f)) if isinstance(f, str) and f else None
                if rec is None:
                    continue
                rows += 1
                c = ranked(rec, b)
                ks = [x[3] for x in c]
                hit = [i for i, k in enumerate(ks) if k in truth_keys[m]]
                first += bool(hit) and hit[0] == 0
                anyw += bool(hit)
                cf = ranked(rec, b, 'freq')
                first_f += bool(cf) and cf[0][3] in truth_keys[m]
            res['generator'][f'{label}|{32 * b}'] = dict(n=n, rows=rows, first=first, first_by_frequency=first_f, anywhere=anyw)
            print(f'  generator, {label:36s} {32 * b:3d} samples: answer first {first}/{n} ({first / n:.1%}) [by frequency {first_f}] | anywhere {anyw}/{n} ({anyw / n:.1%}) | rows generated {rows}')

    # ---- rules
    base_real = np.array([0.0 if tp[m] is None else 1.0 / (tp[m] + 1) for m in mols])
    tail = np.array([tp[m] is not None and tp[m] >= 1 for m in mols])
    absent = np.array([tp[m] is None for m in mols])
    cal = np.array([split.get(m) == 'calibration' for m in mols]) if split else None
    idx_all = RNG.integers(0, len(mols), (4000, len(mols)))
    table = []
    cache = {}

    def evaluate(G, tau, mg, variant, where=1, max_heavy=0):
        """Paired change of the reciprocal rank on the real lists and on the class-3 simulation for one rule."""
        d_real, d_sim = np.zeros(len(mols)), np.zeros(len(mols))
        ins_real = ins_sim = hit_sim = hit_real = prom = 0
        for i, m in enumerate(mols):
            for scen in ('real', 'sim'):
                g = G[scen][i]
                t = tp[m] if scen == 'real' else None
                n = len(lists[m]) - (1 if scen == 'sim' and tp[m] is not None else 0)
                if g is None or not g.get('exists'):
                    continue
                gate = (tau is None or g['tani'] >= tau) and (mg is None or (np.isfinite(g['mist']) and np.isfinite(g['best']) and g['mist'] - g['best'] >= mg))
                gate = gate and (not max_heavy or g['heavy'] <= max_heavy)
                rr, act = rr_after(n, t, True, gate, g['j'], g['is_truth'], variant, where)
                b0 = 0.0 if t is None else 1.0 / (t + 1)
                if scen == 'real':
                    d_real[i] = rr - b0
                    ins_real += act == 1
                    prom += act == 2
                    hit_real += act == 1 and g['is_truth']
                else:
                    d_sim[i] = rr - b0
                    ins_sim += act == 1
                    hit_sim += act == 1 and g['is_truth']
        return dict(d_real=d_real, d_sim=d_sim, ins_real=int(ins_real), ins_sim=int(ins_sim), hit_sim=int(hit_sim), hit_real=int(hit_real), promoted=int(prom))

    for fr, b, order in [(fr, b, o) for fr in ('F1', 'F2') for b in (2, 1) for o in ('sim', 'freq')]:
        G = {scen: [g_of(m, forms.loc[m, fr + ('s' if scen == 'sim' else '')], b, scen, order) for m in mols] for scen in ('real', 'sim')}
        cache[(fr, b, order)] = G
        for tau in TAUS:
            for mg in MARGINS:
                for variant in ('N', 'P'):
                    table.append(dict(formula=fr, samples=32 * b, order=order, tau=tau, margin=mg, variant=variant, **evaluate(G, tau, mg, variant)))

    def summarise(r, mask):
        dt = r['d_real'][mask & tail]
        cost = float(dt.mean()) if len(dt) else 0.0
        gain = float(r['d_sim'][mask].mean())
        return dict(n=int(mask.sum()), real=float(r['d_real'][mask].mean()), tail_n=int((mask & tail).sum()), cost_per_tail_list=cost, sim_gain=gain,
                    projection=W_TAIL * cost + W_ABSENT * gain,
                    real_absent_n=int((mask & absent).sum()), real_absent_gain=float(r['d_real'][mask & absent].mean()) if (mask & absent).any() else 0.0)

    def name(r):
        t = 'none' if r['tau'] is None else f"{r['tau']:.1f}"
        g = 'none' if r['margin'] is None else f"{r['margin']:.2f}"
        return f"{r['formula']} n{r['samples']:<3d} {r['order']:4s} sim>={t:4s} margin>={g:4s} {'promote' if r['variant'] == 'P' else 'insert '}"

    everything = np.ones(len(mols), bool)
    print(f"\n  rules (position 2). real = all real lists; cost = mean delta over the {int(tail.sum())} lists with the answer at ranks 2-25; sim = class-3 simulation (answer removed);")
    print(f'  projection = {W_TAIL} x cost + {W_ABSENT} x sim gain')
    show = [r for r in table if r['variant'] == 'N' and r['samples'] == 64 and r['formula'] == 'F1' and r['order'] == 'sim']
    for r in show:
        s = summarise(r, everything)
        prec = r['hit_sim'] / max(r['ins_sim'], 1)
        print(f"   {name(r)} | real {s['real']:+.4f} (inserted {r['ins_real']}, hits {r['hit_real']}) | cost {s['cost_per_tail_list']:+.4f} | sim: inserted {r['ins_sim']} ({r['ins_sim'] / len(mols):.0%}) hits {r['hit_sim']} (precision {prec:.0%}) gain {s['sim_gain']:+.4f} | projection {s['projection']:+.4f}")
    for r in table:
        res['rules'][name(r)] = dict(all=summarise(r, everything), ins_real=r['ins_real'], ins_sim=r['ins_sim'], hit_sim=r['hit_sim'], hit_real=r['hit_real'], promoted=r['promoted'])

    def ci_proj(r, mask):
        ii = np.flatnonzero(mask)
        idx = ii[RNG.integers(0, len(ii), (4000, len(ii)))]
        dt = np.where(tail, r['d_real'], np.nan)
        with np.errstate(all='ignore'):
            c = np.nan_to_num(np.nanmean(dt[idx], axis=1))
        pr = W_TAIL * c + W_ABSENT * r['d_sim'][idx].mean(1)
        return [float(np.quantile(pr, 0.025)), float(np.quantile(pr, 0.975))], [float(np.quantile(W_TAIL * c, 0.025)), float(np.quantile(W_TAIL * c, 0.975))]

    def read(r, mask, title):
        s = summarise(r, mask)
        cp, cc = ci_proj(r, mask)
        hits = int((r['d_sim'][mask] > 0).sum())
        print(f"   {title}: n {s['n']} | real {s['real']:+.4f} | cost x{W_TAIL} {W_TAIL * s['cost_per_tail_list']:+.4f} [{cc[0]:+.4f},{cc[1]:+.4f}] | sim hits {hits} gain {s['sim_gain']:+.4f} | projection {s['projection']:+.4f} [{cp[0]:+.4f},{cp[1]:+.4f}]"
              f" | really absent ({s['real_absent_n']}): {s['real_absent_gain']:+.4f}")
        return dict(**s, sim_hits=hits, projection_ci=cp, cost_ci=cc)

    if cal is not None and cal.any():
        cand_rules = [r for r in table if r['variant'] == 'N']
        best = max(cand_rules, key=lambda r: summarise(r, cal)['projection'])
        print(f"\n  CHOSEN on the calibration half ({int(cal.sum())} lists): {name(best)}")
        out = dict(rule=name(best), calibration=read(best, cal, 'calibration '), confirmation=read(best, ~cal, 'confirmation'), everything=read(best, everything, 'all lists   '))
        # precision and coverage of the chosen rule on the confirmation half, class-3 simulation
        G = cache[(best['formula'], best['samples'] // 32, best['order'])]['sim']
        ins = hit = 0
        for i, m in enumerate(mols):
            if cal[i]:
                continue
            g = G[i]
            if g is None or not g.get('exists') or g['j'] is not None:
                continue
            gate = (best['tau'] is None or g['tani'] >= best['tau']) and (best['margin'] is None or (np.isfinite(g['mist']) and np.isfinite(g['best']) and g['mist'] - g['best'] >= best['margin']))
            ins += gate
            hit += gate and g['is_truth']
        n_conf = int((~cal).sum())
        out['confirmation_sim'] = dict(inserted=int(ins), hits=int(hit), precision=hit / max(ins, 1), coverage=ins / n_conf)
        c = out['confirmation']
        ok = (hit / max(ins, 1) >= 0.15 and hit >= 15, W_TAIL * c['cost_per_tail_list'] >= -0.003, c['projection'] >= 0.005)
        out['criterion'] = dict(precision_ge_15pct_and_15_hits=bool(ok[0]), projected_cost_ge_minus_0_003=bool(ok[1]), projection_ge_0_005=bool(ok[2]), passes=bool(all(ok)))
        print(f"   confirmation, class-3 simulation: inserted {ins} of {n_conf} ({ins / n_conf:.1%}), hits {hit}, precision {hit / max(ins, 1):.1%}")
        print(f"   CRITERION: precision >= 15 % with >= 15 hits: {ok[0]} | projected cost >= -0.003: {ok[1]} | projection >= +0.005: {ok[2]} -> {'PASSES' if all(ok) else 'DOES NOT PASS'}")
        for sname, mask in strata.items():
            out[sname] = read(best, mask, f'{sname:12s}')
        res['chosen'] = out
    # reference rows whatever the choice: no gate and similarity gates, F1, 64 samples, with intervals
    res['reference'] = {}
    for r in table:
        if r['variant'] == 'N' and r['samples'] == 64 and r['formula'] == 'F1' and r['margin'] is None:      # both orders
            res['reference'][name(r)] = read(r, everything, name(r))
    # secondary readings, NOT used for the choice: a fixed similarity gate of 0.7 with the leader's formula, 64 samples and
    # similarity order; the same with "move up when already in the list below rank 2" (the public rule of another team,
    # which also caps at 30 heavy atoms); position 3; neighbours of the gate
    G2 = cache[('F1', 2, 'sim')]
    res['secondary'] = {}
    for title, kw in (('tau 0.7, insert at rank 2', dict(tau=0.7, mg=None, variant='N')),
                      ('tau 0.7, insert or move up', dict(tau=0.7, mg=None, variant='P')),
                      ('tau 0.7, insert or move up, at most 30 heavy atoms', dict(tau=0.7, mg=None, variant='P', max_heavy=30)),
                      ('tau 0.7, insert at rank 3', dict(tau=0.7, mg=None, variant='N', where=2)),
                      ('tau 0.6, insert or move up', dict(tau=0.6, mg=None, variant='P')),
                      ('tau 0.8, insert or move up', dict(tau=0.8, mg=None, variant='P'))):
        r = evaluate(G2, **kw)
        print(f"  secondary | {title}: real lists inserted {r['ins_real']} (hits {r['hit_real']}) moved up {r['promoted']} | simulation inserted {r['ins_sim']} hits {r['hit_sim']}")
        d = dict(all=read(r, everything, 'all lists   '), ins_real=r['ins_real'], hit_real=r['hit_real'], promoted=r['promoted'], ins_sim=r['ins_sim'], hit_sim=r['hit_sim'])
        if cal is not None and cal.any():
            d['calibration'] = read(r, cal, 'calibration ')
            d['confirmation'] = read(r, ~cal, 'confirmation')
        for sname, mask in strata.items():
            d[sname] = read(r, mask, f'{sname:12s}')
        res['secondary'][title] = d
    # where the simulated hits come from: by the place the answer had in the real list (gate 0.7)
    r = evaluate(G2, 0.7, None, 'N')
    lead = np.array([tp[m] == 0 for m in mols])
    res['sim_hits_by_original_place'] = {}
    for nm, mask in (('the answer was the leader', lead), ('the answer was at ranks 2-25', tail), ('the answer was really absent', absent)):
        hits, hits0 = int((r['d_sim'][mask] > 0).sum()), int(sum(1 for i in np.flatnonzero(mask) if G2['sim'][i] and G2['sim'][i].get('exists') and G2['sim'][i]['is_truth']))
        res['sim_hits_by_original_place'][nm] = dict(n=int(mask.sum()), hits_gate_0_7=hits, generator_first=hits0)
        print(f"  class-3 simulation | {nm}: generator's first structure is the answer {hits0} of {int(mask.sum())} ({hits0 / max(int(mask.sum()), 1):.1%}); inserted with gate 0.7 and correct {hits}")
    # by similarity of the generated structure to the input fingerprint (class-3 simulation, F1, 64 samples, new structures only)
    G = cache[('F1', 2, 'sim')]['sim']
    edges = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)
    line = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [g for g in G if g and g.get('exists') and g['j'] is None and lo <= g['tani'] < hi]
        line.append(f"[{lo},{hi}): {sum(g['is_truth'] for g in sel)}/{len(sel)}")
    print('  class-3 simulation, hits by similarity of the generated structure to the input fingerprint: ' + ' | '.join(line))
    res['sim_by_similarity'] = line
    n_new = sum(1 for g in G if g and g.get('exists') and g['j'] is None)
    n_in = sum(1 for g in G if g and g.get('exists') and g['j'] is not None)
    print(f"  class-3 simulation: generated candidate new {n_new} | already in the list {n_in} | none {len(mols) - n_new - n_in}")
    (HERE / 'results' / f'score_{panel}_{arm}.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')


def scaling():
    """Sample-scaling arm: answer first / anywhere against the number of samples (true formula, 240 molecules of R)."""
    gen = {}
    for p in sorted(glob.glob(str(HERE / 'results' / 'gen_out_R256_*.jsonl'))):
        for l in Path(p).read_text().splitlines():
            try:
                j = json.loads(l)
                gen[j['molecule_id']] = j
            except Exception:
                pass
    if not gen:
        return
    lab = pd.DataFrame(json.load(open(RP / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    print(f'\n################ sample scaling (R, true formula, M050): rows {len(gen)}')
    out = {}
    for b in range(1, 9):
        first = anyw = fok = 0
        for m, rec in gen.items():
            c = ranked(rec, b)
            ks = [x[3] for x in c]
            tk = {lab.loc[m, 'key'], lab.loc[m, 'plain_key']}
            hit = [i for i, k in enumerate(ks) if k in tk]
            first += bool(hit) and hit[0] == 0
            anyw += bool(hit)
            fok += len(c)
        out[32 * b] = dict(first=first, anywhere=anyw, formula_ok_mean=fok / len(gen))
        print(f'  {32 * b:3d} samples: answer first {first}/{len(gen)} ({first / len(gen):.1%}) | anywhere {anyw} ({anyw / len(gen):.1%}) | structures with the formula {fok / len(gen):.1f}')
    sec = np.array([r['seconds'] for r in gen.values()])
    print(f'  seconds per row with 256 samples: median {np.median(sec):.1f}')
    (HERE / 'results' / 'score_scaling.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


def h256():
    """Protocol addendum 2: sample scaling in the timsTOF domain (rows of frigid_bench addendum C, true formula)."""
    rows = []
    for p in sorted(glob.glob(str(HERE / 'results' / 'gen_out_H256_*.jsonl'))):
        for l in Path(p).read_text().splitlines():
            try:
                rows.append(json.loads(l))
            except Exception:
                pass
    if not rows:
        return
    truth = pd.read_parquet(FB / 'private' / 'frigid_truth.parquet').set_index('molecule_id')
    print(f'\n################ sample scaling in timsTOF (addendum 2; true formula): rows {len(rows)}')
    out = {}
    for variant in ('m050', 'm100'):
        for grp, gname in (('e180', 'enveda-180 held out'), ('np', 'natural products outside MassSpecGym')):
            sel = [r for r in rows if r['variant'].startswith(variant) and (truth.loc[r['molecule_id'], 'group'] == 'e180') == (grp == 'e180')]
            if not sel:
                continue
            line = []
            for b in (1, 2, 4, 8):
                first = anyw = first_f = 0
                for r in sel:
                    tk = truth.loc[r['molecule_id'], 'ik14']
                    c = ranked(r, b)
                    ks = [x[3] for x in c]
                    first += bool(ks) and ks[0] == tk
                    anyw += tk in ks
                    cf = ranked(r, b, 'freq')
                    first_f += bool(cf) and cf[0][3] == tk
                out[f'{variant}|{grp}|{32 * b}'] = dict(n=len(sel), first=first, first_by_frequency=first_f, anywhere=anyw)
                line.append(f'{32 * b}: first {first} (by frequency {first_f}), anywhere {anyw}')
            print(f'  {variant} {gname} (n {len(sel)}): ' + ' | '.join(line))
    (HERE / 'results' / 'score_h256.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


def main():
    which = sys.argv[1:] or ['R', 'E', 'H']
    if 'H' in which:
        h256()
    if 'R' in which:
        lab = pd.DataFrame(json.load(open(RP / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
        L = pd.read_parquet(HERE / 'private' / 'lists_R.parquet').sort_values(['molecule_id', 'pos'])
        forms = pd.read_parquet(HERE / 'private' / 'formulas_R.parquet').set_index('molecule_id')
        lists = {m: g.smiles.tolist() for m, g in L.groupby('molecule_id')}
        O = RP / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
        ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key'])
        key_of = {(m, s): k for m, s, k in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
        mk = {m: [key_of.get((m, s)) for s in lists[m]] for m in lists}
        tp = {m: (None if forms.loc[m, 'tp'] < 0 else int(forms.loc[m, 'tp'])) for m in lists}
        tk = {m: {lab.loc[m, 'key'], lab.loc[m, 'plain_key']} for m in lists}
        mols = sorted(lists)
        strata = {'natural products': np.array([lab.loc[m, 'np_status'] == 'natural_product' for m in mols]),
                  'not annotated NP': np.array([lab.loc[m, 'np_status'] != 'natural_product' for m in mols]),
                  'new (800)': np.array([lab.loc[m, 'cohort'] == 'new' for m in mols])}
        run('R', 'M050', lists, mk, tp, tk, forms, strata, {m: lab.loc[m, 'split'] for m in mols})
        scaling()
    if 'E' in which:
        el = pd.read_parquet(ROOT / 'experiments' / 'ice_ft_own_20261123' / 'private' / 'E_lists.parquet').sort_values(['molecule_id', 'pos'])
        forms = pd.read_parquet(HERE / 'private' / 'formulas_E.parquet').set_index('molecule_id')
        el = el[el.molecule_id.isin(set(forms.index))]
        lists = {m: g.smiles.tolist() for m, g in el.groupby('molecule_id')}
        mk = {m: g.key.tolist() for m, g in el.groupby('molecule_id')}
        tp = {m: (None if forms.loc[m, 'tp'] < 0 else int(forms.loc[m, 'tp'])) for m in lists}
        tk = {m: {g.mol.iloc[0]} for m, g in el.groupby('molecule_id')}
        mols = sorted(lists)
        half = {m: ('calibration' if i % 2 == 0 else 'confirmation') for i, m in enumerate(mols)}      # E has no Codex split: alternate identifiers
        for arm in ('M050', 'M'):
            run('E', arm, lists, mk, tp, tk, forms, {}, half)


if __name__ == '__main__':
    main()
