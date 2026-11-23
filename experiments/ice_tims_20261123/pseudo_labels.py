"""ICE-TIMS: a clean reading on the test's own instrument. The visible test has no labels, but molecules with a public
reference spectrum can be recognised by a library search (same adduct, precursor within 10 ppm, cosine >= 0.85 on
sqrt intensities, 0.02 Da). Those hits are used as pseudo-labels: neither ICEBERG checkpoint saw these timsTOF spectra.
Questions: where does the fine-tuned ICEBERG put a library-confirmed structure among the 25 candidates, and how many
confirmed leaders would the free mode demote?

    .venv\\Scripts\\python.exe -X utf8 pseudo_labels.py        (from this folder)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from score import RES, lists_of, load, rerank

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOL, PPM, MINCOS, MINPEAKS = 0.02, 10.0, 0.85, 4


def cosine(qm, qi, lm, li):
    """Greedy matched-peak cosine on sqrt intensities; returns (cosine, matched peaks)."""
    if len(qm) == 0 or len(lm) == 0:
        return 0.0, 0
    qi = np.sqrt(qi); li = np.sqrt(li)
    qi = qi / max(np.linalg.norm(qi), 1e-12); li = li / max(np.linalg.norm(li), 1e-12)
    j = np.searchsorted(lm, qm - TOL)
    pairs = []
    for a in range(len(qm)):
        b = j[a]
        while b < len(lm) and lm[b] <= qm[a] + TOL:
            pairs.append((qi[a] * li[b], a, b)); b += 1
    pairs.sort(reverse=True)
    ua, ub, s, n = set(), set(), 0.0, 0
    for p, a, b in pairs:
        if a in ua or b in ub:
            continue
        ua.add(a); ub.add(b); s += p; n += 1
    return float(s), n


def key14(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def main():
    t = pd.read_parquet(ROOT / 'data' / 'test.parquet', columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    # pass 1: which library rows share adduct and precursor with a test spectrum
    tq = t[['adduct', 'precursor_mz']].drop_duplicates()
    by_ad = {a: np.sort(g.precursor_mz.to_numpy()) for a, g in tq.groupby('adduct')}
    parts = []
    for g in range(pf.metadata.num_row_groups):
        h = pf.read_row_group(g, columns=['ingest_lib', 'adduct', 'precursor_mz']).to_pandas()
        keep = np.zeros(len(h), bool)
        lib = ~h.ingest_lib.isin(['enveda-180', 'enveda-np-examples']).to_numpy()
        for a, pm in by_ad.items():
            m = (h.adduct == a).to_numpy() & lib
            if not m.any():
                continue
            x = h.precursor_mz.to_numpy()[m]
            i = np.searchsorted(pm, x)
            lo = np.abs(pm[np.clip(i - 1, 0, len(pm) - 1)] - x); hi = np.abs(pm[np.clip(i, 0, len(pm) - 1)] - x)
            ok = np.minimum(lo, hi) <= x * PPM * 1e-6
            idx = np.flatnonzero(m)[ok]
            keep[idx] = True
        if keep.any():
            full = pf.read_row_group(g, columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()[keep]
            parts.append(full)
    lib = pd.concat(parts, ignore_index=True)
    print('library spectra sharing adduct and precursor with a test spectrum:', len(lib), '| structures', lib.inchikey14.nunique())
    lib_by_ad = {a: g.sort_values('precursor_mz').reset_index(drop=True) for a, g in lib.groupby('adduct')}
    best = {}
    for mid, ad, pm, qm, qi in zip(t.molecule_id, t.adduct, t.precursor_mz, t.ms2_mzs, t.ms2_normalized_intensities):
        g = lib_by_ad.get(ad)
        if g is None:
            continue
        x = g.precursor_mz.to_numpy()
        lo, hi = np.searchsorted(x, pm * (1 - PPM * 1e-6)), np.searchsorted(x, pm * (1 + PPM * 1e-6))
        qm = np.asarray(qm, float); qi = np.asarray(qi, float)
        o = np.argsort(qm); qm, qi = qm[o], qi[o]
        keep = qm < pm - 1.5                      # drop the precursor region: it matches for every isomer
        qm, qi = qm[keep], qi[keep]
        for r in range(lo, hi):
            lm = np.asarray(g.ms2_mzs.iloc[r], float); li = np.asarray(g.ms2_normalized_intensities.iloc[r], float)
            o = np.argsort(lm); lm, li = lm[o], li[o]
            kp = lm < g.precursor_mz.iloc[r] - 1.5
            c, n = cosine(qm, qi, lm[kp], li[kp])
            if n >= MINPEAKS:
                k = g.inchikey14.iloc[r]
                d = best.setdefault(mid, {})
                if c > d.get(k, (0, 0))[0]:
                    d[k] = (c, n)
    hits = {}
    for mid, d in best.items():
        ranked = sorted(d.items(), key=lambda kv: -kv[1][0])
        if ranked and ranked[0][1][0] >= MINCOS:
            second = ranked[1][1][0] if len(ranked) > 1 else 0.0
            hits[mid] = dict(key=ranked[0][0], cos=ranked[0][1][0], peaks=ranked[0][1][1], second=second)
    print(f'molecules with a library hit >= {MINCOS}: {len(hits)} of {t.molecule_id.nunique()}')
    out = dict(hits=len(hits))
    for tag, jobs in (('ft3', ['c_n25_ft3']), ('ft2', ['c_n25_ft2']), ('ft3+ft2', ['c_n25_ft3', 'c_n25_ft2'])):
        d = load(jobs)
        if d is None:
            continue
        L = lists_of(d)
        rows = []
        for mid, h in hits.items():
            ice, sm = L[mid]
            ks = [key14(s) for s in sm]
            pos = [i for i, k in enumerate(ks) if k == h['key']]
            if not pos:
                continue
            tp = pos[0]
            v = np.where(np.isfinite(ice), ice, -np.inf)
            rows.append(dict(mid=mid, tp=tp, ice_rank=1 + int((v > v[tp]).sum()), cos=h['cos'], n=len(sm), ice=ice))
        r = pd.DataFrame(rows)
        if len(r) == 0:
            continue
        s = dict(n=int(len(r)), list_top1=float((r.tp == 0).mean()), ice_top1=float((r.ice_rank == 1).mean()), ice_top3=float((r.ice_rank <= 3).mean()),
                 ice_mrr=float((1 / r.ice_rank).mean()), ice_median=float(r.ice_rank.median()), candidates_mean=float(r.n.mean()))
        print(f'\n#### {tag}: confirmed structure present in the list for {s["n"]} molecules; it leads the list in {s["list_top1"]:.1%}')
        print(f'   ICEBERG alone among the {s["candidates_mean"]:.0f} candidates: top-1 {s["ice_top1"]:.1%}, top-3 {s["ice_top3"]:.1%}, MRR {s["ice_mrr"]:.3f}, median rank {s["ice_median"]:.0f}')
        base = (1 / (r.tp + 1)).to_numpy()
        fus = []
        for mode in ('safe', 'free'):
            for n in (5, 10, 25):
                for w in (0.25, 0.5, 1.0):
                    new = []
                    for tp, ice in zip(r.tp, r.ice):
                        o = rerank(ice, n, w, mode)
                        new.append(1.0 / (int(np.flatnonzero(o == tp)[0]) + 1))
                    new = np.array(new)
                    f = dict(mode=mode, n=n, w=w, delta=float((new - base).mean()), up=int((new > base + 1e-9).sum()), down=int((new < base - 1e-9).sum()),
                             leaders_lost=int(((base == 1) & (new < 1)).sum()), leaders_gained=int(((base < 1) & (new == 1)).sum()))
                    fus.append(f)
                    if w == 0.5 or mode == 'free':
                        print(f"   {mode:4s} N {n:2d} w {w:<4} pseudo-MRR {base.mean():.4f} -> {new.mean():.4f} ({f['delta']:+.4f}) up/down {f['up']}/{f['down']} | confirmed leaders lost {f['leaders_lost']}, gained {f['leaders_gained']}")
        s['fusion'] = fus
        out[tag] = s
    (RES / 'pseudo_labels.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
