"""EXP99 (E-B): direct library matches (cosine >= 0.8, >= 4 matched peaks, same adduct, |dprec| <= 0.01) of the
query spectra against refreshed open libraries (MassBank-open 2026-11, sergiomalv open MS/MS = GNPS + MassBank +
MultiMS2), excluding CASMI/Enveda/NIST records. Panels with truth (357 + 250 NP): new hits = library leader == truth
while the 0.531 rank 1 != truth; harms = library leader != truth while rank 1 == truth.
Visible test: count queries whose library leader differs from the 0.531 rank 1."""
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'baseline/kaggle_v1/source_decoded'))
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
import analog_core as ac  # noqa: E402
from metric_key import metric_key  # noqa: E402

LIB = ROOT / 'ext_libs'
ADD = {'[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+'}
COS, NM, PTOL = 0.8, 4, 0.01


@lru_cache(None)
def mkey(s):
    try:
        return metric_key(s)
    except Exception:  # noqa: BLE001
        return None


def load_libs():
    a = pd.read_parquet(LIB / 'markbarney__casmi26-massbank-open-202611/spectra.parquet')
    a = a[~a.is_casmi_subset.fillna(False).astype(bool)]
    a = pd.DataFrame(dict(src='mb_open', smiles=a.smiles, adduct=a.adduct, prec=a.precursor_mz, mz=a.mzs, it=a.intensities))
    b = pd.read_parquet(LIB / 'sergiomalv__casmi-open-msms-spectra/public_spectra.parquet',
                        columns=['library', 'smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    b = b[~b.library.str.contains('CASMI|ENVEDA|NIST', case=False, na=False)]
    b = pd.DataFrame(dict(src=b.library, smiles=b.smiles, adduct=b.adduct, prec=b.precursor_mz, mz=b.ms2_mzs,
                          it=b.ms2_normalized_intensities))
    L = pd.concat([a, b], ignore_index=True)
    L['prec'] = pd.to_numeric(L.prec, errors='coerce')
    L = L[L.adduct.isin(ADD) & L.prec.notna() & L.mz.notna() & L.it.notna()].reset_index(drop=True)
    L['mz'] = [np.asarray(x, dtype=float) for x in L.mz]
    L['it'] = [np.asarray(x, dtype=float) for x in L.it]
    L = L[[len(m) == len(i) and len(m) > 0 for m, i in zip(L.mz, L.it)]].reset_index(drop=True)
    peaks = [ac.top_peaks(m, i, p) for m, i, p in zip(L.mz, L.it, L.prec)]
    L['pm'] = [x[0] for x in peaks]
    L['pi'] = [x[1] for x in peaks]
    L = L[L.pm.map(len) >= 3].drop(columns=['mz', 'it']).sort_values(['adduct', 'prec']).reset_index(drop=True)
    print('library spectra', len(L), L.src.value_counts().head(8).to_dict(), flush=True)
    return {a: g.reset_index(drop=True) for a, g in L.groupby('adduct')}


def leaders(q, libs):
    """q: DataFrame of one molecule's spectra -> (best cos, smiles) over all spectra."""
    best = (0.0, None)
    for r in q.itertuples(index=False):
        g = libs.get(r.adduct)
        if g is None:
            continue
        qm, qi = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(qm) < 3:
            continue
        lo, hi = np.searchsorted(g.prec.values, [r.precursor_mz - PTOL, r.precursor_mz + PTOL])
        for j in range(lo, hi):
            sc, nm = ac.modcos(qm, qi, g.pm.iat[j], g.pi.iat[j], 0.0, ac.FRAG_TOL)
            if nm >= NM and sc > best[0]:
                best = (sc, g.smiles.iat[j])
    return best


def main():
    libs = load_libs()
    out = {}
    panel = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet')
    truth = {}
    for lf in ('exp03/panel/labels.json', 'exp03/panel/ciead/labels.json', 'exp07/myco_panel/labels.json',
               'exp29/labels.json', 'exp83/panel/labels.json', 'exp92/labels.json'):
        for r in json.loads((ROOT / lf).read_bytes()):
            truth[r['molecule_id']] = (r['truth_metric_key'], 'np250' if 'exp92' in lf else 'p357')
    top1 = {}
    for f in ('exp03/base531/results/replay_ranked.csv', 'exp03/base531/ciead/results/replay_ranked.csv',
              'exp07/base531/results/replay_ranked.csv', 'exp87/p63_out/submission_base0531.csv',
              'exp92/np_out/submission_base0531.csv'):
        b = pd.read_csv(ROOT / f, dtype=str, keep_default_na=False)
        top1.update({m: s.split(';')[0] for m, s in zip(b.molecule_id, b.smiles)})
    rows = []
    for mid, q in panel.groupby('molecule_id'):
        sc, smi = leaders(q, libs)
        t, grp = truth[mid]
        r1 = mkey(top1[mid]) == t
        lk = mkey(smi) if smi and sc >= COS else None
        rows.append(dict(mid=mid, group=grp, cos=round(sc, 3), lib_is_truth=lk == t if lk else None, base_top1_ok=r1,
                         lib_eq_top1=(lk == mkey(top1[mid])) if lk else None))
    D = pd.DataFrame(rows)
    D.to_csv(Path(__file__).with_name('eb_panel.csv'), index=False)
    for g, x in D.groupby('group'):
        m = x[x.lib_is_truth.notna()]
        out[g] = dict(n=len(x), matched=len(m), lib_truth=int(m.lib_is_truth.astype(bool).sum()),
                      new_hits=int((m.lib_is_truth.astype(bool) & ~m.base_top1_ok).sum()),
                      harms=int((~m.lib_is_truth.astype(bool) & m.base_top1_ok).sum()),
                      lib_differs_top1=int((~m.lib_eq_top1.astype(bool)).sum()))
    vt = pd.read_parquet(ROOT / 'exp92/np_input/comp/test.parquet')
    vs = pd.read_csv(ROOT / 'baseline/team_control_0531/visible/submission.csv', dtype=str, keep_default_na=False)
    vtop = {m: s.split(';')[0] for m, s in zip(vs.molecule_id, vs.smiles)}
    n = diff = 0
    for mid, q in vt.groupby('molecule_id'):
        sc, smi = leaders(q, libs)
        if smi and sc >= COS:
            n += 1
            diff += mkey(smi) != mkey(vtop.get(mid, '')) if vtop.get(mid) else 1
    out['visible_test'] = dict(molecules=int(vt.molecule_id.nunique()), matched=n, leader_differs_from_0531_top1=int(diff))
    Path(__file__).with_name('eb.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
