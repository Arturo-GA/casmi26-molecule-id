"""Characterize observed acquisition modes on the public spectra, without identities or labels."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def products(row):
    mz = np.asarray(row.ms2_mzs)
    intensity = np.asarray(row.ms2_normalized_intensities)
    mask = (mz >= 20) & (mz < row.precursor_mz - 2) & (intensity >= .01 * intensity.max()) & (intensity > 0)
    pos = np.flatnonzero(mask)
    pos = pos[np.argsort(-intensity[pos], kind="stable")]
    kept = []
    for i in pos:
        if all(abs(mz[i] - mz[j]) > max(.005, mz[i] * 1e-5) for j in kept):
            kept.append(i)
    return mz[kept], intensity[kept]


def compare(pair):
    left, right = [products(v) for v in pair]
    a, ai = left
    b, bi = right
    if not len(a) or not len(b):
        return None
    def extra(x, y):
        return sum(not np.any(abs(y - m) <= max(.005, m * 1e-5)) for m in x[:10])
    x, y = a[:60], b[:60]
    w, z = np.sqrt(ai[:60]), np.sqrt(bi[:60])
    rows, cols = np.where(abs(x[:,None] - y) <= np.maximum(.005, x[:,None] * 1e-5))
    used_x, used_y, value = set(), set(), 0.
    for weight, i, j in sorted(zip(w[rows] * z[cols], rows, cols), reverse=True):
        if i not in used_x and j not in used_y:
            used_x.add(i)
            used_y.add(j)
            value += weight
    return dict(extra_left=int(extra(a, b)), extra_right=int(extra(b, a)),
                cosine=float(value / (np.linalg.norm(w) * np.linalg.norm(z))))


def closest(pairs):
    possible = [(abs(x.precursor_mz - y.precursor_mz), x.spectrum_id, y.spectrum_id, x, y) for x,y in pairs
                if abs(x.precursor_mz - y.precursor_mz) <= max(.002, min(x.precursor_mz,y.precursor_mz)*1e-5)]
    if possible:
        return min(possible, key=lambda v: v[:3])[-2:]


def main():
    q = pd.read_parquet(HERE.parents[1]/"data/test.parquet")
    out = {"mixed_vs_40": [], "replicate_40": []}
    for (mol, adduct, mode, instrument), g in q.groupby(["molecule_id","adduct","ionization_mode","instrument_type"]):
        rows = list(g.itertuples())
        mixed = [r for r in rows if tuple(r.collision_energy_ev) == (20,40,60)]
        single = [r for r in rows if tuple(r.collision_energy_ev) == (40,)]
        for name, pairs in [("mixed_vs_40", ((x,y) for x in mixed for y in single)),
                            ("replicate_40", combinations(single, 2))]:
            pair = closest(pairs)
            if pair:
                result = compare(pair)
                if result:
                    out[name].append(dict(molecule_id=mol, adduct=adduct, mode=mode,
                                          spectra=[r.spectrum_id for r in pair], **result))
    summary = {}
    for name, rows in out.items():
        if not rows:
            summary[name] = dict(pairs=0, molecules=0)
            continue
        df = pd.DataFrame(rows)
        summary[name] = dict(pairs=len(rows), molecules=df.molecule_id.nunique(),
                             molecules_with_extra_left=int(df.groupby("molecule_id").extra_left.max().gt(0).sum()),
                             molecules_with_extra_right=int(df.groupby("molecule_id").extra_right.max().gt(0).sum()),
                             median_cosine=float(df.groupby("molecule_id").cosine.median().median()))
    (HERE/"paired_acquisitions.json").write_text(json.dumps(dict(summary=summary, pairs=out),indent=2),encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
