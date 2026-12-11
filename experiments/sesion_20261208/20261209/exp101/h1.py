"""EXP101 H-1: structural-family prior (SNAP-MS-like) as a rank column on ranks 2-25 (rank 1 kept).
Queries of one set are linked when their best spectrum pair has cosine >= 0.7 (same adduct, analog_core.modcos with the
precursor shift); in a connected family of >= 3 queries each candidate gets the max Morgan-2 Dice similarity to the
top-5 candidates of the other family members. s_i = -log(1+i) + w * z(bonus).
Base lists: 0.531 final lists and the P-1 lists (STRAT off), each with and without the H-3b prior (w=0.3).
Control: family links drawn at random with the same family sizes. Output: exp101/h1.json"""
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'baseline/kaggle_v1/source_decoded'))
import analog_core as ac  # noqa: E402
import p1  # noqa: E402
import h3b  # noqa: E402
BLIND = {'rypar': 'exp03/panel/blind', 'ciead': 'exp03/panel/ciead/blind', 'myco': 'exp07/myco_panel/blind',
         'np250': 'exp92/np_input/blind'}
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
WS = [0.2, 0.3, 0.5]


@lru_cache(None)
def fp(s):
    m = Chem.MolFromSmiles(s)
    return GEN.GetFingerprint(m) if m is not None else None


def families(qs, thr=0.7):
    ids = sorted(qs)
    par = {m: m for m in ids}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            best = 0.0
            for aa, pa, ma, ia in qs[a][:3]:
                for bb, pb, mb, ib in qs[b][:3]:
                    if aa != bb:
                        continue
                    sc, nm = ac.modcos(ma, ia, mb, ib, pa - pb, ac.FRAG_TOL)
                    if nm >= 4:
                        best = max(best, sc)
            if best >= thr:
                par[find(a)] = find(b)
    fam = {}
    for m in ids:
        fam.setdefault(find(m), []).append(m)
    return {m: [x for x in fam[find(m)] if x != m] for m in ids if len(fam[find(m)]) >= 3}


def bonus(ss, mates, lists):
    ref = [fp(s) for o in mates for s in lists[o][:5]]
    ref = [r for r in ref if r is not None]
    out = []
    for s in ss:
        f = fp(s)
        out.append(max(DataStructs.BulkDiceSimilarity(f, ref)) if f is not None and ref else np.nan)
    return out


def main():
    pop = pd.read_csv('C:/casmi_data/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                      usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
    rng = np.random.default_rng(9001)
    rows = []
    for name, (ld, d, g) in p1.SETS.items():
        if name not in BLIND:
            continue
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / ld / 'labels.json').read_bytes())}
        fin = p1.rd(d, 'replay_ranked.csv') or p1.rd(d, 'submission_base0531.csv')
        pre = p1.rd(d, 'submission_pre_strat.csv')
        bef = p1.rd(d, 'replay_before_rank1.csv') or p1.rd(d, 'submission_pre_c2probe.csv')
        panel = pd.read_parquet(ROOT / BLIND[name] / 'casmi_blind_panel.parquet')
        qs = {}
        for r in panel.itertuples(index=False):
            m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(m) >= 3:
                qs.setdefault(r.molecule_id, []).append((r.adduct, float(r.precursor_mz), m, i))
        qs = {m: v for m, v in qs.items() if m in fin}
        fam = families(qs)
        ids = sorted(qs)
        sizes = sorted({len(v) + 1 for v in fam.values()})
        rfam = {m: list(rng.choice([x for x in ids if x != m], size=len(v), replace=False)) for m, v in fam.items()}
        lists = {}
        for m in fin:
            F = fin[m].split(';'); P = pre[m].split(';'); B = bef[m].split(';')
            N = list(P)
            if F[0] != B[0]:
                N = [F[0]] + [x for x in N if x != F[0]]
            lists[m] = {'on': F[:25], 'off': N[:25]}
        top = {m: v['on'] for m, v in lists.items()}
        print(name, 'queries', len(qs), 'in families', len(fam), 'sizes', sizes[:10], flush=True)
        for m, t in lab.items():
            if m not in lists:
                continue
            rec = dict(group=g, mid=m, fam=m in fam)
            for base in ('on', 'off'):
                ss = lists[m][base]
                ks = [p1.mk(s) for s in ss]
                rr = lambda kk: 1 / (kk.index(t) + 1) if t in kk else 0.0  # noqa: E731
                rec[base] = rr(ks)
                kp = h3b.rerank(ks, [pop.get(k, np.nan) for k in ks], 0.3)
                sp = [ss[ks.index(k)] for k in kp]
                rec[base + '_p'] = rr(kp)
                for tag, mates in (('fam', fam.get(m)), ('rnd', rfam.get(m))):
                    for w in WS:
                        for b2, S, K in ((base, ss, ks), (base + '_p', sp, kp)):
                            if mates:
                                bo = bonus(S, mates, top)
                                K2 = h3b.rerank(K, bo, w)
                                rec[f'{b2}_{tag}{w}'] = rr(K2)
                            else:
                                rec[f'{b2}_{tag}{w}'] = rec[b2]
            rows.append(rec)
    X = pd.DataFrame(rows)
    X.to_csv(HERE / 'h1_rows.csv', index=False)
    res = {}
    for g, x in X.groupby('group'):
        r = {'n': len(x), 'in_family': int(x.fam.sum())}
        for b2 in ('on', 'off', 'on_p', 'off_p'):
            r[b2] = round(x[b2].mean(), 4)
            for tag in ('fam', 'rnd'):
                for w in WS:
                    c = f'{b2}_{tag}{w}'
                    dd = (x[c] - x[b2]).to_numpy()
                    bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
                    r[c] = dict(d=round(dd.mean(), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                                up=int((dd > 0).sum()), down=int((dd < 0).sum()))
        res[g] = r
    (HERE / 'h1.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
