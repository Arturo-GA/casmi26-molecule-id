"""EXP86: test-set siblings as parents for analog generation (label-free construction).

For every query in a panel, find "sisters" in the same panel: same adduct, modified cosine >= 0.6,
and precursor shift matching a single modification (+O, +CH2, +H2O, +hexose, +acetyl, +prenyl,
+methoxy, +2H, and the reverse). The sister's .531 first place, if reliable (first place stable
across the intermediate .531 stage outputs, label-free), is used as parent; the modification is
applied with RDKit reactions to generate children. Labels are used ONLY to evaluate.
Control: a random sister with the same precursor-mass shift class drawn from a different panel
query (spectral link broken).
"""
import json, sys, random
from functools import lru_cache
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

canonical = lru_cache(maxsize=None)(metric_key)
PANELS = {'rypar': (ROOT / 'exp03/panel', ROOT / 'exp03/base531/results'),
          'ciead': (ROOT / 'exp03/panel/ciead', ROOT / 'exp03/base531/ciead/results'),
          'myco': (ROOT / 'exp07/myco_panel', ROOT / 'exp07/base531/results')}
MODS = {'+O': 15.994915, '+CH2': 14.015650, '+H2O': 18.010565, '+hexose': 162.052824, '+acetyl': 42.010565,
        '+prenyl': 68.062600, '+methoxy': 30.010565, '+2H': 2.015650, '+pentose': 132.042259,
        '+deoxyhexose': 146.057909, '+malonyl': 86.000394, '+glucuronide': 176.032088}
TOL = 0.005
GLC = 'OC1C(O)C(O)C(CO)OC1'
RXN = {
    '+O': ['[cH:1]>>[c:1]O', '[CX4;H1,H2:1]>>[C:1]O'],
    '+CH2': ['[OX2H1:1][c,C:2]>>C[O:1][*:2]', '[NX3;H1,H2;!$(NC=O):1]>>C[N:1]', '[CX3:1](=O)[OH1:2]>>[C:1](=O)[O:2]C',
             '[cH:1]>>[c:1]C'],
    '+H2O': ['[C:1]=[C:2]>>[C:1](O)[C:2]'],
    '+hexose': ['[OX2H1:1][c,C:2]>>[*:2][O:1]C1OC(CO)C(O)C(O)C1O'],
    '+pentose': ['[OX2H1:1][c,C:2]>>[*:2][O:1]C1OCC(O)C(O)C1O'],
    '+deoxyhexose': ['[OX2H1:1][c,C:2]>>[*:2][O:1]C1OC(C)C(O)C(O)C1O'],
    '+glucuronide': ['[OX2H1:1][c,C:2]>>[*:2][O:1]C1OC(C(=O)O)C(O)C(O)C1O'],
    '+malonyl': ['[OX2H1:1][C:2]>>[*:2][O:1]C(=O)CC(=O)O'],
    '+acetyl': ['[OX2H1:1][c,C:2]>>[*:2][O:1]C(C)=O'],
    '+prenyl': ['[cH:1]>>[c:1]CC=C(C)C', '[OX2H1:1][c:2]>>[c:2][O:1]CC=C(C)C'],
    '+methoxy': ['[cH:1]>>[c:1]OC'],
    '+2H': ['[C:1]=[C:2]>>[C:1][C:2]'],
}
RXN_REV = {
    '+O': ['[c:1][OH1]>>[cH:1]', '[CX4:1][OH1]>>[C:1]'],
    '+CH2': ['[CH3][O:1][c,C:2]>>[O:1][*:2]', '[CH3][N:1]>>[N:1]', '[C:1](=O)[O:2][CH3]>>[C:1](=O)[O:2]', '[c:1][CH3]>>[cH:1]'],
    '+H2O': ['[C:1]([OH1])[C;!H0:2]>>[C:1]=[C:2]'],
    '+hexose': ['[*:2][O:1][CH1]1[O][CH1]([CH2][OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[*:2][O:1]'],
    '+pentose': ['[*:2][O:1][CH1]1[O][CH2][CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[*:2][O:1]'],
    '+deoxyhexose': ['[*:2][O:1][CH1]1[O][CH1]([CH3])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[*:2][O:1]'],
    '+glucuronide': ['[*:2][O:1][CH1]1[O][CH1](C(=O)[OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[*:2][O:1]'],
    '+malonyl': ['[*:2][O:1]C(=O)[CH2]C(=O)[OH1]>>[*:2][O:1]'],
    '+acetyl': ['[*:2][O:1]C(=O)[CH3]>>[*:2][O:1]'],
    '+prenyl': ['[c:1][CH2][CH1]=C([CH3])[CH3]>>[cH:1]', '[c:2][O:1][CH2][CH1]=C([CH3])[CH3]>>[c:2][O:1]'],
    '+methoxy': ['[c:1][O][CH3]>>[cH:1]'],
    '+2H': ['[CH1,CH2:1]-[CH1,CH2:2]>>[C:1]=[C:2]'],
}
COMPILED = {(k, d): [AllChem.ReactionFromSmarts(s) for s in v] for d, src in ((1, RXN), (-1, RXN_REV)) for k, v in src.items()}


def mod_cos(a, b, shift, tol=0.01):
    (ma, ia), (mb, ib) = a, b
    ia, ib = np.sqrt(ia), np.sqrt(ib)
    na, nb = np.linalg.norm(ia), np.linalg.norm(ib)
    if na == 0 or nb == 0:
        return 0.0
    pairs = []
    for i, m in enumerate(ma):
        for s in (0.0, shift):
            j = np.where(np.abs(mb - (m + s)) <= tol)[0]
            for jj in j:
                pairs.append((ia[i] * ib[jj], i, jj))
    pairs.sort(reverse=True)
    ua, ub, tot = set(), set(), 0.0
    for v, i, j in pairs:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); tot += v
    return tot / (na * nb)


def children(parent_smiles, mod, direction, limit=400):
    m = Chem.MolFromSmiles(parent_smiles)
    if m is None:
        return {}
    out = {}
    for rxn in COMPILED[(mod, direction)]:
        try:
            prods = rxn.RunReactants((m,), maxProducts=limit)
        except Exception:
            continue
        for p in prods:
            p = p[0]
            try:
                Chem.SanitizeMol(p)
                s = Chem.MolToSmiles(p)
                k = canonical(s)
            except Exception:
                continue
            if k:
                out.setdefault(k, s)
    return out


def stage_first_places(results):
    firsts = {}
    for f in sorted(results.glob('submission_pre_*.csv')) + [results / 'replay_ranked.csv']:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        for mid, s in zip(d.molecule_id, d.smiles):
            firsts.setdefault(mid, []).append(canonical(s.split(';')[0]))
    return firsts


def run_panel(name, folder, results, rng):
    labels = {r['molecule_id']: r for r in json.loads((folder / 'labels.json').read_bytes())}
    sp = pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet')
    base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    firsts = stage_first_places(results)
    spec = {}
    for r in sp.itertuples():
        mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
        spec.setdefault(r.molecule_id, []).append((r.adduct, float(r.precursor_mz), (mz, it)))
    mids = sorted(spec)
    rows, links = [], []
    for q in mids:
        truth = labels[q]['truth_metric_key']
        blist = [canonical(s) for s in base[q].split(';')]
        brank = blist.index(truth) + 1 if truth in blist[:25] else 0
        for s in mids:
            if s == q:
                continue
            best = None
            for aq, pq, xq in spec[q]:
                for as_, ps, xs in spec[s]:
                    if aq != as_:
                        continue
                    dm = pq - ps
                    for mod, mass in MODS.items():
                        for d in (1, -1):
                            if abs(dm - d * mass) <= TOL:
                                c = mod_cos(xs, xq, dm)
                                if c >= 0.6 and (best is None or c > best[0]):
                                    best = (c, mod, d)
            if best:
                links.append(dict(panel=name, q=q, s=s, cos=round(best[0], 3), mod=best[1], dir=best[2]))
    L = pd.DataFrame(links)
    res = []
    for q in mids:
        truth = labels[q]['truth_metric_key']
        blist = [canonical(x) for x in base[q].split(';')]
        brank = blist.index(truth) + 1 if truth in blist[:25] else 0
        sub = L[L.q == q] if len(L) else L
        rec = dict(panel=name, mid=q, base_rank=brank, n_sisters=int(len(sub)), reliable_sisters=0,
                   gen_exact=False, gen_exact_reliable=False, n_children=0, oracle_exact=False, control_exact=False)
        for r in sub.itertuples():
            f = firsts.get(r.s, [])
            reliable = len(f) >= 3 and len(set(f)) == 1
            top1 = base[r.s].split(';')[0]
            ch = children(top1, r.mod, r.dir)
            rec['n_children'] += len(ch)
            if truth in ch:
                rec['gen_exact'] = True
                rec['gen_exact_reliable'] |= reliable
            rec['reliable_sisters'] += reliable
            och = children(labels[r.s]['smiles'], r.mod, r.dir)
            rec['oracle_exact'] |= truth in och
            # control: random other query's top1 with the same modification
            other = rng.choice([m for m in mids if m not in (q, r.s)])
            cch = children(base[other].split(';')[0], r.mod, r.dir)
            rec['control_exact'] |= truth in cch
        res.append(rec)
    return L, pd.DataFrame(res)


def formula_collisions():
    out = {}
    for name, (folder, results) in PANELS.items():
        base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False)
        labels = {r['molecule_id']: r for r in json.loads((folder / 'labels.json').read_bytes())}
        tops = [canonical(s.split(';')[0]) for s in base.smiles]
        c = Counter(tops)
        dup = {k: v for k, v in c.items() if v > 1}
        rows = [(m, canonical(s.split(';')[0])) for m, s in zip(base.molecule_id, base.smiles)]
        correct_in_dup = sum(1 for m, k in rows if k in dup and labels[m]['truth_metric_key'] == k)
        out[name] = dict(queries=len(rows), duplicated_first_places=len(dup), queries_in_collisions=sum(dup.values()),
                         of_which_correct=correct_in_dup)
    return out


def main():
    rng = random.Random(8601)
    allL, allR = [], []
    for name, (folder, results) in PANELS.items():
        L, R = run_panel(name, folder, results, rng)
        allL.append(L); allR.append(R)
        print(name, 'links', len(L), 'queries with sister', int((R.n_sisters > 0).sum()), '/', len(R),
              'misses', int((R.base_rank == 0).sum()),
              'gen exact (miss)', int((R.gen_exact & (R.base_rank == 0)).sum()),
              'gen exact reliable (miss)', int((R.gen_exact_reliable & (R.base_rank == 0)).sum()),
              'oracle exact (miss)', int((R.oracle_exact & (R.base_rank == 0)).sum()),
              'control exact (miss)', int((R.control_exact & (R.base_rank == 0)).sum()), flush=True)
    L = pd.concat(allL, ignore_index=True); R = pd.concat(allR, ignore_index=True)
    L.to_csv(HERE / 'links.csv', index=False); R.to_csv(HERE / 'queries.csv', index=False)
    fc = formula_collisions()
    summ = dict(links=int(len(L)), queries=int(len(R)), with_sister=int((R.n_sisters > 0).sum()),
                with_reliable_sister=int((R.reliable_sisters > 0).sum()),
                misses=int((R.base_rank == 0).sum()),
                miss_gen_exact=int((R.gen_exact & (R.base_rank == 0)).sum()),
                miss_gen_exact_reliable=int((R.gen_exact_reliable & (R.base_rank == 0)).sum()),
                miss_oracle_exact=int((R.oracle_exact & (R.base_rank == 0)).sum()),
                miss_control_exact=int((R.control_exact & (R.base_rank == 0)).sum()),
                median_children=float(R.loc[R.n_children > 0, 'n_children'].median()) if (R.n_children > 0).any() else 0,
                by_mod=L['mod'].value_counts().to_dict() if len(L) else {}, formula_collisions=fc)
    (HERE / 'summary.json').write_text(json.dumps(summ, indent=1), encoding='utf-8')
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
