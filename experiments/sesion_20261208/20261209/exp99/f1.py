"""EXP100 (F-1): Enveda's weighted spectral similarity (Engler Hart et al., JASMS 2024): m/z-frequency (IDF) weight
and low-intensity boost, against the plain cosine, for direct library matching. Everything else frozen.

Library: NP-free competition train (no enveda-np-examples) + open libraries of E-B (no CASMI/Enveda/NIST records).
Queries: the 607 panel (357 external + 250 Enveda NP) with truth. Same adduct, |dprec| <= 0.01, binned cosine
(0.01 Da bins, +-1 bin), best library structure per query over its spectra.
Variants: plain = sqrt(int) (as in the 0.531 analog channel); low = int^0.25; idf = sqrt(int)*idf; low_idf = int^0.25*idf.
Per variant: correct crossings (leader == truth and score >= 0.8), wrong crossings (leader != truth, >= 0.8),
new hits / harms vs the 0.531 rank 1, and the rank of the true structure among library structures in the window.
Control: the same with spectra of another query of the same panel group and nearest precursor (donor)."""
import json, math, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
sys.path.insert(0, str(HERE))
from metric_key import metric_key  # noqa: E402
import e_b  # noqa: E402

BIN, PTOL, TH = 0.01, 0.01, 0.8
VARS = ('plain', 'low', 'idf', 'low_idf')


@lru_cache(None)
def mkey(s):
    try:
        return metric_key(s)
    except Exception:  # noqa: BLE001
        return None


def clean(mz, it, prec):
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    k = (mz < prec - 0.5) & (it > 0)
    mz, it = mz[k], it[k]
    if len(mz) > 50:
        o = np.argsort(-it)[:50]; mz, it = mz[o], it[o]
    return mz, it / it.max() if len(it) else it


def load():
    t = pq.read_table(ROOT / 'exp92/np_input/comp/train.parquet',
                      columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs',
                               'ms2_normalized_intensities'])
    tr = t.to_pandas()
    tr = pd.DataFrame(dict(src='train:' + tr.ingest_lib, smiles=tr.normalized_smiles, key=tr.inchikey14, adduct=tr.adduct,
                           prec=tr.precursor_mz, mz=tr.ms2_mzs, it=tr.ms2_normalized_intensities))
    a = pd.read_parquet(e_b.LIB / 'markbarney__casmi26-massbank-open-202611/spectra.parquet')
    a = a[~a.is_casmi_subset.fillna(False).astype(bool)]
    a = pd.DataFrame(dict(src='mb_open', smiles=a.smiles, key=None, adduct=a.adduct, prec=a.precursor_mz, mz=a.mzs, it=a.intensities))
    b = pd.read_parquet(e_b.LIB / 'sergiomalv__casmi-open-msms-spectra/public_spectra.parquet',
                        columns=['library', 'canon_ik14', 'smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    b = b[~b.library.str.contains('CASMI|ENVEDA|NIST', case=False, na=False)]
    b = pd.DataFrame(dict(src=b.library, smiles=b.smiles, key=b.canon_ik14, adduct=b.adduct, prec=b.precursor_mz,
                          mz=b.ms2_mzs, it=b.ms2_normalized_intensities))
    L = pd.concat([tr, a, b], ignore_index=True)
    L['prec'] = pd.to_numeric(L.prec, errors='coerce')
    L = L[L.adduct.isin(e_b.ADD) & L.prec.notna() & L.mz.notna() & L.it.notna()].reset_index(drop=True)
    pk = [clean(m, i, p) for m, i, p in zip(L.mz, L.it, L.prec)]
    L['pm'] = [x[0] for x in pk]; L['pi'] = [x[1] for x in pk]
    L = L[L.pm.map(len) >= 3].drop(columns=['mz', 'it']).sort_values(['adduct', 'prec']).reset_index(drop=True)
    df = Counter()
    for m in L.pm:
        df.update(set(np.round(m / BIN).astype(np.int64).tolist()))
    N = len(L)
    print('library', N, 'spectra', flush=True)
    return {k: g.reset_index(drop=True) for k, g in L.groupby('adduct')}, df, N


def vec(mz, it, var, df, N):
    b = np.round(mz / BIN).astype(np.int64)
    w = it ** (0.25 if var.startswith('low') else 0.5)
    if var.endswith('idf'):
        w = w * np.array([math.log((N + 1) / (df.get(int(x), 0) + 1)) for x in b])
    v = {}
    for x, y in zip(b.tolist(), w.tolist()):
        v[x] = max(v.get(x, 0.0), y)
    n = math.sqrt(sum(y * y for y in v.values())) or 1.0
    return {k: y / n for k, y in v.items()}


def cos(q, l):
    s = 0.0
    used = set()
    for k, y in sorted(q.items(), key=lambda kv: -kv[1]):
        for kk in (k, k - 1, k + 1):
            if kk in l and kk not in used:
                s += y * l[kk]; used.add(kk); break
    return s


def score_query(spectra, libs, df, N, cache):
    """spectra: list of (adduct, prec, mz, it) -> {var: {structure_key: best score}}"""
    out = {v: {} for v in VARS}
    for add, prec, mz, it in spectra:
        g = libs.get(add)
        if g is None:
            continue
        qm, qi = clean(mz, it, prec)
        if len(qm) < 3:
            continue
        lo, hi = np.searchsorted(g.prec.values, [prec - PTOL, prec + PTOL])
        qv = {v: vec(qm, qi, v, df, N) for v in VARS}
        for j in range(lo, hi):
            key = g.key.iat[j]
            if not isinstance(key, str) or not key:
                s = g.smiles.iat[j]
                if s not in cache:
                    cache[s] = mkey(s)
                key = cache[s]
            if not key:
                continue
            for v in VARS:
                lv = vec(g.pm.iat[j], g.pi.iat[j], v, df, N)
                sc = cos(qv[v], lv)
                if sc > out[v].get(key, 0):
                    out[v][key] = sc
    return out


def main():
    libs, df, N = load()
    panel = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet')
    truth, grp = {}, {}
    for lf in ('exp03/panel/labels.json', 'exp03/panel/ciead/labels.json', 'exp07/myco_panel/labels.json',
               'exp29/labels.json', 'exp83/panel/labels.json', 'exp92/labels.json'):
        for r in json.loads((ROOT / lf).read_bytes()):
            truth[r['molecule_id']] = r['truth_metric_key']
            grp[r['molecule_id']] = 'np250' if 'exp92' in lf else 'p357'
    top1 = {}
    for f in ('exp03/base531/results/replay_ranked.csv', 'exp03/base531/ciead/results/replay_ranked.csv',
              'exp07/base531/results/replay_ranked.csv', 'exp87/p63_out/submission_base0531.csv',
              'exp92/np_out/submission_base0531.csv'):
        b = pd.read_csv(ROOT / f, dtype=str, keep_default_na=False)
        top1.update({m: mkey(s.split(';')[0]) for m, s in zip(b.molecule_id, b.smiles)})
    spec = {m: [(r.adduct, float(r.precursor_mz), r.ms2_mzs, r.ms2_normalized_intensities) for r in q.itertuples()]
            for m, q in panel.groupby('molecule_id')}
    pm = panel.groupby('molecule_id').precursor_mz.first()
    mids = sorted(spec)
    donor = {}
    for m in mids:
        cand = [x for x in mids if x != m and grp[x] == grp[m]]
        donor[m] = min(cand, key=lambda x: abs(pm[x] - pm[m]))
    cache, rows = {}, []
    for i, m in enumerate(mids):
        t = truth[m]
        for arm, src in (('actual', m), ('donor', donor[m])):
            # donor: other query's spectra, but placed at this query's precursor so the window is the same
            sp = spec[src] if arm == 'actual' else [(a, pm[m] + (p - pm[src]), mz, it) for a, p, mz, it in spec[src]]
            S = score_query(sp, libs, df, N, cache)
            rec = dict(mid=m, group=grp[m], arm=arm, base_top1_ok=top1[m] == t)
            for v in VARS:
                d = S[v]
                lead = max(d, key=d.get) if d else None
                sc = d.get(lead, 0) if lead else 0
                rec[f'{v}_score'] = round(sc, 4)
                rec[f'{v}_lead_truth'] = lead == t if lead else None
                rec[f'{v}_lead_top1'] = lead == top1[m] if lead else None
                rec[f'{v}_true_rank'] = (sorted(d.values(), reverse=True).index(d[t]) + 1) if t in d else 0
            rows.append(rec)
        if i % 50 == 0:
            print(i, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(HERE / 'f1_rows.csv', index=False)
    res = {}
    for (g, arm), x in D.groupby(['group', 'arm']):
        for v in VARS:
            c = x[x[f'{v}_score'] >= TH]
            lt = c[f'{v}_lead_truth'].astype(bool)
            res[f'{g}/{arm}/{v}'] = dict(
                cross_correct=int(lt.sum()), cross_wrong=int((~lt).sum()),
                new_hits=int((lt & ~c.base_top1_ok).sum()), harms=int((~lt & c.base_top1_ok).sum()),
                true_in_window=int((x[f'{v}_true_rank'] > 0).sum()),
                true_rank1=int((x[f'{v}_true_rank'] == 1).sum()),
                mean_rr_true=round(float((1 / x[f'{v}_true_rank'].where(x[f'{v}_true_rank'] > 0)).fillna(0).mean()), 4))
    (HERE / 'f1.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v)


if __name__ == '__main__':
    main()
