"""Choose unopened atlas queries from the three panels with frozen native ranks."""

from collections import Counter
from hashlib import blake2b
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp61"))
import prepare as first


def select(mid, frame, spectra, candidates):
    hypotheses = [first.formula(s) for s in candidates[:3]]
    formula = next((f for f, n in Counter(f for f, _ in hypotheses if f).items() if n >= 2), None)
    if not formula:
        return
    exact = next(m for f, m in hypotheses if f == formula)
    for sign, adduct in first.ADDUCT.items():
        views = frame[frame.adduct.eq(adduct)]
        if views.empty:
            continue
        measured = float(views.precursor_mz.median())
        neutral = measured + (first.PROTON if sign == "neg" else -first.PROTON)
        if abs(neutral - exact) > max(.003, exact * 15e-6):
            continue
        medians = spectra.loc[spectra.adduct.eq(adduct)].groupby("molecule_id").precursor_mz.median()
        donors = sorted((abs(mz - measured), other) for other, mz in medians.items()
                        if other != mid and abs(mz - measured) > .03)
        if donors:
            return dict(formula=formula, sign=sign, neutral_mass=neutral, views=len(views), donor=donors[0][1])


def main():
    old = [ROOT / e / "cohort.json" for e in ("exp61", "exp62")]
    excluded = {mid for p in old for panel in first.read(p).values() for mid in panel}
    frozen, stamps = {}, {}
    for panel in ("rypar", "ciead", "myco"):
        src = ROOT / first.PANELS[panel] / "blind/casmi_blind_panel.parquet"
        assert first.sha(src) == first.read(src.parent / "blind_manifest.json")["sha256"]
        spectra = pd.read_parquet(src)
        frames = dict(tuple(spectra.groupby("molecule_id")))
        smiles, base, basefile = first.lists(panel)
        keys = sorted(set(frames) & set(base) - excluded,
                      key=lambda k: blake2b(("70:" + k).encode(), digest_size=12).digest())
        frozen[panel] = {}
        for mid in keys:
            assert [first.key(s) for s in smiles[mid][:3]] == base[mid][:3]
            row = select(mid, frames[mid], spectra, smiles[mid])
            if row:
                frozen[panel][mid] = row
            if len(frozen[panel]) == 12:
                break
        assert len(frozen[panel]) == 12 and not (set(frozen[panel]) & excluded)
        stamps[panel] = dict(spectra=first.sha(src), base=first.sha(basefile))
    path = HERE / "cohort.json"
    path.write_text(json.dumps(frozen, indent=2), encoding="utf8")
    seal = dict(cohort=first.sha(path), sources=stamps, excluded=[first.sha(p) for p in old],
                protocol=first.sha(HERE / "PROTOCOL.md"), code=first.sha(Path(__file__)))
    (HERE / "cohort_freeze.json").write_text(json.dumps(seal, indent=2), encoding="utf8")
    print({p: len(g) for p, g in frozen.items()})


if __name__ == "__main__":
    main()
