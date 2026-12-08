"""C0: lectura del criterio (PROTOCOL 6-7, adendas A y B) con los puntajes del pod y la referencia F.

    .venv\\Scripts\\python.exe -I experiments\\glacier_tims_c0_20261207\\evaluate.py [--dry-run-with-f]

Entradas: private/items.parquet y cands.parquet (verdad y candidatas), pod_out/io/score_<brazo>_<conjunto>_<modo>.json
(runner del paquete publico; modo negativo con la copia), pod_out/io/choice.json (C y C2 elegidos en validacion),
pod_out/io/magma_plan.json (N) y results/score_F_<conjunto>.json (MetFrag-lite sin entrenar).
Rango de la verdadera entre sus candidatas (empates: rango medio; puntaje nulo = por debajo de todo); MRR, puesto 1 y
entre los 3 primeros; azar = E[1/rango] = H_n / n. Diferencias pareadas por molecula con IC95 por remuestreo de
moleculas (4.000 remuestras, semilla 20261207).
Criterio (seccion 7):
  PASA-POS: (i) [M+H]+ P1+P1b: C - Z >= +0,03, IC95 > 0 y >= 2 |C2 - C|; (ii) [M+H]+ P2: C - Z >= -0,01.
  PASA-NEG: (iii) [M-H]- P1+P1b+P2: C - F >= +0,03 con IC95 > 0, C - azar >= +0,10 y |C2 - C| <= (C - F) / 2.
Veto (12.1, 13.3): la misma diferencia sin las rivales con una unidad entrenada (cand_train_min_order en [0, N)); fuera
los items con menos de 4 candidatas; dudoso si no llega a +0,015 o su IC95 incluye 0. Se informa siempre.
Informa sin decidir: ISO-amplio, P3, [M+Na]+ y [M+CH2O2-H]-, tamano, energia unica o fusionada, z(C) + z(F).
--dry-run-with-f usa F en lugar de Z, C y C2 solo para probar el codigo (escribe results/evaluation_dryrun.json).
Escribe results/evaluation.json y imprime el resumen.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIV, RES, POD = HERE / 'private', HERE / 'results', HERE / 'pod_out'
SEED, NBOOT = 20261207, 4000


def load_runner(arm, sset):
    d = {}
    for mode in ('pos', 'neg'):
        f = POD / 'io' / f'score_{arm}_{sset}_{mode}.json'
        if f.exists():
            d.update(json.loads(f.read_text(encoding='utf-8')))
    return d


def load_f(sset):
    f = RES / f'score_F_{sset}.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}


def zs(v):
    """z-score dentro de la lista (nulos = minimo - 1 desviacion)."""
    x = np.array([np.nan if s is None else s for s in v], float)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return np.zeros(len(x))
    m, sd = x[ok].mean(), x[ok].std()
    z = (x - m) / sd if sd > 0 else np.zeros(len(x))
    z[~ok] = (z[ok].min() if ok.any() else 0.0) - 1.0
    return z


def rank_of(cands, truth, scores, keep=None):
    """rango de la verdadera; scores: dict smiles -> puntaje o None (o array alineado con cands)."""
    if keep is not None:
        cands = [c for c in cands if c in keep or c == truth]
    if isinstance(scores, dict):
        v = [scores.get(c) for c in cands]
    else:
        v = list(scores)
    x = np.array([-np.inf if s is None or not np.isfinite(s) else float(s) for s in v])
    t = x[cands.index(truth)]
    better = int((x > t).sum())
    ties = int((x == t).sum())
    return better + (ties + 1) / 2.0, len(cands)


class Panel:
    def __init__(self, items, cands_by_mid, truth_by_mid, scores):
        self.items, self.cands, self.truth, self.scores = items, cands_by_mid, truth_by_mid, scores

    def rr(self, arm, mids, keep_by_mid=None):
        out, n_c = [], []
        for m in mids:
            k = keep_by_mid.get(m) if keep_by_mid is not None else None
            if arm == 'random':
                cl = self.cands[m] if k is None else [c for c in self.cands[m] if c in k or c == self.truth[m]]
                n = len(cl)
                out.append(sum(1.0 / i for i in range(1, n + 1)) / n)
                n_c.append(n)
                continue
            if arm.startswith('zfuse:'):
                a, b = arm.split(':')[1].split('+')
                cl = self.cands[m] if k is None else [c for c in self.cands[m] if c in k or c == self.truth[m]]
                za = zs([self.scores[a].get(m, {}).get(c) for c in cl])
                zb = zs([self.scores[b].get(m, {}).get(c) for c in cl])
                r, n = rank_of(cl, self.truth[m], za + zb)
            else:
                r, n = rank_of(self.cands[m], self.truth[m], self.scores[arm].get(m, {}), k)
            out.append(1.0 / r)
            n_c.append(n)
        return np.array(out), np.array(n_c)


def boot_diff(a, b, rng_seed=SEED):
    d = a - b
    if len(d) == 0:
        return dict(n=0, delta=None, ci95=[None, None])
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(d), size=(NBOOT, len(d)))
    bs = d[idx].mean(axis=1)
    return dict(n=int(len(d)), delta=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def summ(rr):
    return dict(n=int(len(rr)), mrr=float(rr.mean()) if len(rr) else None,
                top1=float((rr == 1.0).mean()) if len(rr) else None, top3=float((rr >= 1 / 3.0).mean()) if len(rr) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run-with-f', action='store_true')
    a = ap.parse_args()
    it = pd.read_parquet(PRIV / 'items.parquet')
    cd = pd.read_parquet(PRIV / 'cands.parquet')
    cands = cd.groupby('mid', sort=False).cand.agg(list).to_dict()
    truth = cd[cd.is_truth].set_index('mid').cand.to_dict()
    tmin = dict(zip(zip(cd.mid, cd.cand), cd.cand_train_min_order))
    if a.dry_run_with_f:
        choice, N = dict(C='F', C2='F'), 10 ** 9
    else:
        choice = json.loads((POD / 'io' / 'choice.json').read_text(encoding='utf-8'))
        N = int(json.loads((POD / 'io' / 'magma_plan.json').read_text(encoding='utf-8'))['N'])
    C, C2 = choice['C'], choice['C2']
    arms = ['Z', C, C2] if not a.dry_run_with_f else []
    scores = {}
    for sset in ('decide', 'other', 'wide'):
        f = load_f(sset)
        scores.setdefault('F', {}).update(f)
        for arm in set(arms):
            scores.setdefault(arm, {}).update(load_runner(arm, sset))
    if a.dry_run_with_f:
        for arm in ('Z', 'C', 'C2'):
            scores[arm] = scores['F']
        C, C2 = 'C', 'C2'
    P = Panel(it, cands, truth, scores)
    keep = {m: {c for c in cands[m] if not (0 <= tmin[(m, c)] < N)} for m in cands}

    def mids(**q):
        s = it
        for k, v in q.items():
            s = s[s[k].isin(v if isinstance(v, (list, tuple, set)) else [v])]
        return list(s.mid)

    rep = dict(C=C, C2=C2, N=N, choice=choice if not a.dry_run_with_f else None, coverage={})
    for arm in ('Z', C, C2, 'F'):
        n_c = sum(len(cands[m]) for m in it.mid[it.set.isin(['decide', 'other', 'wide'])])
        n_ok = sum(1 for m in it.mid[it.set.isin(['decide', 'other', 'wide'])] for c in cands[m]
                   if scores.get(arm, {}).get(m, {}).get(c) is not None)
        rep['coverage'][arm] = round(n_ok / max(1, n_c), 4)

    pos_dec = mids(set='decide', adduct='[M+H]+', panel=['P1', 'P1b'])
    pos_grd = mids(set='decide', adduct='[M+H]+', panel='P2')
    neg_dec = mids(set='decide', adduct='[M-H]-')
    g = {}
    for name, ms, arms_ in (('pos_P1P1b', pos_dec, ['Z', C, C2, 'F', 'random']), ('pos_P2', pos_grd, ['Z', C, C2, 'F', 'random']),
                            ('neg_P1P1bP2', neg_dec, ['Z', C, C2, 'F', 'random'])):
        g[name] = {arm: P.rr(arm, ms)[0] for arm in arms_}
    rep['groups'] = {name: {arm: summ(v) for arm, v in d.items()} for name, d in g.items()}

    # criterio
    d_i = boot_diff(g['pos_P1P1b'][C], g['pos_P1P1b']['Z'])
    seed_i = float(g['pos_P1P1b'][C2].mean() - g['pos_P1P1b'][C].mean())
    d_ii = boot_diff(g['pos_P2'][C], g['pos_P2']['Z'])
    d_iii = boot_diff(g['neg_P1P1bP2'][C], g['neg_P1P1bP2']['F'])
    d_rand = float(g['neg_P1P1bP2'][C].mean() - g['neg_P1P1bP2']['random'].mean())
    seed_iii = float(g['neg_P1P1bP2'][C2].mean() - g['neg_P1P1bP2'][C].mean())
    i_ok = d_i['delta'] >= 0.03 and d_i['ci95'][0] > 0 and d_i['delta'] >= 2 * abs(seed_i)
    ii_ok = d_ii['delta'] >= -0.01
    iii_ok = d_iii['delta'] >= 0.03 and d_iii['ci95'][0] > 0 and d_rand >= 0.10 and abs(seed_iii) <= d_iii['delta'] / 2
    rep['criterion'] = dict(
        i=dict(C_minus_Z=d_i, C2_minus_C=seed_i, ok=bool(i_ok)),
        ii=dict(C_minus_Z=d_ii, ok=bool(ii_ok)),
        iii=dict(C_minus_F=d_iii, C_minus_random=d_rand, C2_minus_C=seed_iii, ok=bool(iii_ok)),
        PASA_POS=bool(i_ok and ii_ok), PASA_NEG=bool(iii_ok))

    # veto (12.1 / 13.3): sin rivales entrenadas, items con >= 4 candidatas
    def vetoed(ms, arm_a, arm_b):
        ms2 = [m for m in ms if len([c for c in cands[m] if c in keep[m] or c == truth[m]]) >= 4]
        ra, _ = P.rr(arm_a, ms2, keep)
        rb, _ = P.rr(arm_b, ms2, keep)
        d = boot_diff(ra, rb)
        removed = float(np.mean([1 - len([c for c in cands[m] if c in keep[m] or c == truth[m]]) / len(cands[m]) for m in ms]))
        return dict(items=len(ms2), items_dropped=len(ms) - len(ms2), share_candidates_removed=round(removed, 4), diff=d,
                    doubtful=bool(d['delta'] is None or d['delta'] < 0.015 or d['ci95'][0] <= 0))
    rep['veto'] = dict(i=vetoed(pos_dec, C, 'Z'), iii=vetoed(neg_dec, C, 'F'))

    # informativo
    info = {}
    for name, ms, arms_ in (
            ('wide_pos_P1P1b', mids(set='wide', adduct='[M+H]+'), ['Z', C, 'F', 'random']),
            ('wide_neg_P1P1b', mids(set='wide', adduct='[M-H]-'), ['Z', C, 'F', 'random']),
            ('P3_pos', mids(set='other', panel='P3', adduct='[M+H]+'), ['Z', C, C2, 'F', 'random']),
            ('P3_neg', mids(set='other', panel='P3', adduct='[M-H]-'), ['Z', C, C2, 'F', 'random']),
            ('Na_all_panels', mids(set='other', adduct='[M+Na]+'), ['Z', C, C2, 'F', 'random']),
            ('formate_all_panels', mids(set='other', adduct='[M+CH2O2-H]-'), ['Z', C, C2, 'F', 'random'])):
        info[name] = {arm: summ(P.rr(arm, ms)[0]) for arm in arms_}
    for name, ms in (('pos_P1P1b', pos_dec), ('neg_P1P1bP2', neg_dec), ('pos_P2', pos_grd)):
        sub = it.set_index('mid').loc[ms]
        size = pd.cut(sub.heavy, [0, 25, 35, 1000], labels=['<=25', '26-35', '>35'])
        energy = np.where(sub.n_single == sub.n_spectra, 'single_only', np.where(sub.n_single == 0, 'merged_only', 'mixed'))
        for lab, grp in (('size', size), ('energy', energy)):
            for val in pd.unique(np.asarray(grp)):
                sel = [m for m, x in zip(ms, np.asarray(grp)) if x == val]
                info.setdefault(f'{name}_{lab}', {})[str(val)] = dict(
                    n=len(sel), C_minus_Z=boot_diff(P.rr(C, sel)[0], P.rr('Z', sel)[0]),
                    C_minus_F=boot_diff(P.rr(C, sel)[0], P.rr('F', sel)[0]))
        info[f'{name}_fusion'] = {f'z({C})+z(F)': summ(P.rr(f'zfuse:{C}+F', ms)[0]), C: summ(P.rr(C, ms)[0]),
                                  'F': summ(P.rr('F', ms)[0]),
                                  'fusion_minus_C': boot_diff(P.rr(f'zfuse:{C}+F', ms)[0], P.rr(C, ms)[0]),
                                  'fusion_minus_F': boot_diff(P.rr(f'zfuse:{C}+F', ms)[0], P.rr('F', ms)[0])}
    rep['informative'] = info
    out = RES / ('evaluation_dryrun.json' if a.dry_run_with_f else 'evaluation.json')
    out.write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')

    def f3(x):
        return 'NA' if x is None else f'{x:+.4f}'
    print(f"C={C} C2={C2} N={N} coverage={rep['coverage']}")
    for name, d in rep['groups'].items():
        print(f"{name}: " + ' | '.join(f"{arm} MRR {v['mrr']:.4f} top1 {v['top1']:.3f} (n {v['n']})" for arm, v in d.items()))
    cr = rep['criterion']
    print(f"(i)   C-Z {f3(cr['i']['C_minus_Z']['delta'])} CI {[round(x, 4) for x in cr['i']['C_minus_Z']['ci95']]} C2-C {f3(cr['i']['C2_minus_C'])} -> {cr['i']['ok']}")
    print(f"(ii)  C-Z {f3(cr['ii']['C_minus_Z']['delta'])} CI {[round(x, 4) for x in cr['ii']['C_minus_Z']['ci95']]} -> {cr['ii']['ok']}")
    print(f"(iii) C-F {f3(cr['iii']['C_minus_F']['delta'])} CI {[round(x, 4) for x in cr['iii']['C_minus_F']['ci95']]} C-azar {f3(cr['iii']['C_minus_random'])} C2-C {f3(cr['iii']['C2_minus_C'])} -> {cr['iii']['ok']}")
    print(f"PASA-POS {cr['PASA_POS']} | PASA-NEG {cr['PASA_NEG']}")
    for k, v in rep['veto'].items():
        print(f"veto ({k}): items {v['items']} (fuera {v['items_dropped']}), rivales quitadas {v['share_candidates_removed']:.3f}, "
              f"diff {f3(v['diff']['delta'])} CI {[None if x is None else round(x, 4) for x in v['diff']['ci95']]} dudoso {v['doubtful']}")
    print(f'escrito {out.name}')


if __name__ == '__main__':
    main()
