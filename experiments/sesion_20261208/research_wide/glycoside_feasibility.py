"""Count interpretable aromatic hexoside linkage disputes before investing in a reranker."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
PANELS = {"rypar": ("exp03/panel", "exp03/base531/results"),
          "ciead": ("exp03/panel/ciead", "exp03/base531/ciead/results"),
          "myco": ("exp07/myco_panel", "exp07/base531/results")}


@lru_cache(maxsize=None)
def aromatic_hexoside(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    found = set()
    for ids in mol.GetRingInfo().AtomRings():
        if len(ids) != 6:
            continue
        ring = [mol.GetAtomWithIdx(i) for i in ids]
        if sorted(a.GetAtomicNum() for a in ring) != [6, 6, 6, 6, 6, 8] or any(a.GetIsAromatic() for a in ring):
            continue
        def outside(atom):
            return [n for n in atom.GetNeighbors() if n.GetIdx() not in ids]
        oxy = sum(any(n.GetAtomicNum() == 8 for n in outside(a)) for a in ring)
        if oxy < 3:
            continue
        oxygen = next(a for a in ring if a.GetAtomicNum() == 8)
        for carbon in oxygen.GetNeighbors():
            if carbon.GetIdx() not in ids:
                continue
            for ag in outside(carbon):
                if ag.GetAtomicNum() == 6 and ag.GetIsAromatic():
                    found.add("C")
                if ag.GetAtomicNum() == 8 and any(n.GetIsAromatic() for n in ag.GetNeighbors()):
                    found.add("O")
    return "".join(sorted(found))


def signal(row):
    if row.adduct != "[M-H]-":
        return ""
    loss = row.precursor_mz - np.array(row.ms2_mzs)
    abundance = np.array(row.ms2_normalized_intensities)
    if not len(abundance):
        return ""
    strong = loss[abundance >= 0.05 * abundance.max()]
    peaks = [bool(np.any(np.abs(strong - m) <= 0.015)) for m in (90.03169, 120.04226, 162.05282)]
    if peaks[0] and peaks[1] and not peaks[2]:
        return "C"
    if peaks[2] and not peaks[0] and not peaks[1]:
        return "O"
    return ""


def probe(panel, base_dir):
    spectra = pd.read_parquet(ROOT / panel / "blind/casmi_blind_panel.parquet")
    calls = {}
    for mid, group in spectra.groupby("molecule_id"):
        votes = {signal(row) for row in group.itertuples()} - {""}
        if len(votes) == 1:
            calls[mid] = votes.pop()
    out = {"queries": int(spectra.molecule_id.nunique()), "spectral_votes": len(calls)}
    path = ROOT / base_dir / "replay_ranked.csv"
    if path.is_file():
        base = pd.read_csv(path).set_index("molecule_id")
        disputes, flips = [], []
        for mid, call in calls.items():
            tags = [aromatic_hexoside(s) for s in base.at[mid, "smiles"].split(";")]
            if "C" in tags and "O" in tags:
                disputes.append(mid)
                if tags[0] in ("C", "O") and tags[0] != call:
                    flips.append(mid)
        out.update(top25_linkage_disputes_with_vote=len(disputes), eligible_rank1_corrections=len(flips))
    return out


if __name__ == "__main__":
    result = {name: probe(*paths) for name, paths in PANELS.items()}
    (ROOT / "research_wide/glycoside_feasibility.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
