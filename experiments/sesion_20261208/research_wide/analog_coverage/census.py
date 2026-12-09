"""Audit analogue coverage of frozen Exp19 conflicts using disjoint experimental sources."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "baseline/kaggle_v1/source_decoded"), str(ROOT / "exp19" / "competition_candidate" / "runtime"),
                str(ROOT / "exp01/competition_candidate/runtime")]
from analog_core import FRAG_TOL, MIN_MATCH, MIN_SCORE, modcos, top_peaks
from metric_key import metric_key, metric_smiles


PANELS = {
    "rypar": ROOT / "exp03/panel",
    "ciead": ROOT / "exp03/panel/ciead",
    "myco": ROOT / "exp07/myco_panel",
    "mfsa": ROOT / "exp18/mfsa_panel",
}
BASE = {"rypar": ROOT / "exp03/base531/results", "ciead": ROOT / "exp03/base531/ciead/results",
        "myco": ROOT / "exp07/base531/results"}
RANKED = ROOT / "exp19/run/blind"
PREDICTION_FREEZE = RANKED / "prediction_freeze.json"
GENERATOR = GetMorganGenerator(radius=2, fpSize=4096)


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def ref_rows(panel, spectra):
    labels = pd.read_json(PANELS[panel] / "labels.json").set_index("molecule_id")
    assert labels.index.is_unique and not labels.truth_metric_key.duplicated().any()
    if panel == "rypar":
        qc = json.loads((PANELS[panel] / "label_qc.json").read_bytes())
        labels = labels.drop([entry["molecule_id"] for entry in qc["exclude_from_sensitivity"]])
    if panel == "mfsa":
        labels = labels.loc[labels.source_sample_id.isin(["DA02", "DA05"])]
    assert all(metric_key(row.smiles) == row.truth_metric_key for row in labels.itertuples())
    return {mid: (row.truth_metric_key, row.smiles, spectra[mid]) for mid, row in labels.iterrows()}


def read_spectra(panel):
    blind = PANELS[panel] / "blind"
    path = blind / "casmi_blind_panel.parquet"
    expected = json.loads((blind / "blind_manifest.json").read_bytes())["sha256"]
    assert sha(path) == expected
    spectra = defaultdict(list)
    for row in pd.read_parquet(path).itertuples(index=False):
        mz, it = np.asarray(row.ms2_mzs), np.asarray(row.ms2_normalized_intensities)
        valid = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        p = float(row.precursor_mz)
        mz, it = top_peaks(mz[valid], it[valid], p)
        spectra[row.molecule_id].append((row.adduct, p, mz, it))
    return spectra


def best_match(left, right):
    matches = []
    for adduct, p, mz, it in left:
        for radduct, rp, rmz, rit in right:
            if adduct == radduct and min(len(mz), len(rmz)) >= MIN_MATCH:
                matches.append(modcos(mz, it, rmz, rit, p-rp, FRAG_TOL))
    return matches


def fp(smiles):
    return GENERATOR.GetFingerprint(Chem.MolFromSmiles(metric_smiles(smiles)))


def reference_fingerprints(rows):
    return {mid: (key, fp(smiles), scans) for mid, (key, smiles, scans) in rows.items()}


def conflict_rows(panel):
    src = RANKED / panel
    frozen = json.loads(PREDICTION_FREEZE.read_bytes())["panels"][panel]["files"]
    assert all(sha(src / name) == digest for name, digest in frozen.items())
    rows = json.loads((src / "query_decisions.json").read_bytes())
    known = {row["molecule_id"]: row for row in rows if row["status"] == "leader_disagreement"}
    leaders = {}
    for name, file in (("fresh", "fresh_ranked.parquet"), ("isdb", "isdb_ranked.parquet")):
        frame = pd.read_parquet(src / file, columns=["molecule_id", "metric_key", "smiles", "rank_high"])
        winners = frame[frame.molecule_id.isin(known) & frame.rank_high.eq(1)].set_index("molecule_id")
        assert len(winners) == len(known)
        assert all(winners.at[mid, "metric_key"] == row[f"{name}_leader"] for mid, row in known.items())
        leaders[name] = winners
    replay = BASE[panel] / "replay_ranked.csv"
    base = None
    if replay.is_file():
        receipt = json.loads((BASE[panel] / "replay_audit.json").read_bytes())
        assert sha(replay) == receipt["final_sha"]
        base = pd.read_csv(replay).set_index("molecule_id").smiles
    for mid, row in sorted(known.items()):
        a, b = row["fresh_leader"], row["isdb_leader"]
        base_smiles = base[mid].split(";")[0] if base is not None else None
        base_key = metric_key(base_smiles)
        heads = (a, b, base_key)
        spectra_heads = fp(leaders["fresh"].at[mid, "smiles"]), fp(leaders["isdb"].at[mid, "smiles"])
        yield mid, heads, spectra_heads, fp(base_smiles) if base_key and base_key not in (a, b) else None


def coverage(panel, spectra, references):
    rows = []
    for mid, (a, b, base), (fpa, fpb), fp_base in conflict_rows(panel):
        broad, strong, near, discriminate = {}, {}, {}, {}
        loose_near, strong_near_030, any_head = set(), set(), set()
        for name, refs in references.items():
            if panel == name:
                continue
            for _, (key, ref, scans) in refs.items():
                if key in (a, b, base):
                    continue
                matches = best_match(spectra[mid], scans)
                loose = max((s for s, k in matches if k >= MIN_MATCH and s >= MIN_SCORE), default=0)
                if not loose:
                    continue
                broad[key] = loose
                ta, tb = DataStructs.TanimotoSimilarity(fpa, ref), DataStructs.TanimotoSimilarity(fpb, ref)
                max_sim = max(ta, tb)
                if max_sim >= .45:
                    loose_near.add(key)
                score = max((s for s, k in matches if k >= 6 and s >= .60), default=0)
                if not score:
                    continue
                strong[key] = score
                if max_sim >= .30:
                    strong_near_030.add(key)
                if max_sim >= .45 or (fp_base is not None and DataStructs.TanimotoSimilarity(fp_base, ref) >= .45):
                    any_head.add(key)
                if max_sim >= .45:
                    near[key] = score
                    if abs(ta-tb) >= .10:
                        discriminate[key] = name
        rows.append(dict(molecule_id=mid, base_available=base is not None, base_matches_either=base in (a, b),
                         loose=len(broad), strong=len(strong), strong_near=len(near),
                         discriminative=len(discriminate), discriminative_sources=dict(Counter(discriminate.values())),
                         loose_near=len(loose_near), strong_near_030=len(strong_near_030), any_head=len(any_head)))
    return rows


def main():
    assert rdBase.rdkitVersion == "2026.03.3"
    spectra = {p: read_spectra(p) for p in PANELS}
    raw_refs = {p: ref_rows(p, data) for p, data in spectra.items()}
    all_keys = [key for src in raw_refs.values() for key, _, _ in src.values()]
    assert len(set(all_keys)) == len(all_keys), "Reference connectivity shared across sources"
    refs = {p: reference_fingerprints(rows) for p, rows in raw_refs.items()}
    result = {p: coverage(p, spectra[p], refs) for p in BASE}
    summary = {p: {"conflicts": len(rows), "base_matches_either": sum(r["base_matches_either"] for r in rows)
                   if any(r["base_available"] for r in rows) else None,
                   **{f"{name}_ge_{n}": sum(r[name] >= n for r in rows) for n in (1, 3)
                      for name in ("loose", "strong", "strong_near", "discriminative", "loose_near",
                                   "strong_near_030", "any_head")}}
               for p, rows in result.items()}
    paths = [Path(__file__), PREDICTION_FREEZE, ROOT / "baseline/kaggle_v1/source_decoded/analog_core.py",
             PANELS["rypar"] / "label_qc.json"]
    paths += [folder / rel for folder in PANELS.values()
              for rel in ("labels.json", "blind/blind_manifest.json", "blind/casmi_blind_panel.parquet")]
    paths += [RANKED / p / f for p in BASE
              for f in ("query_decisions.json", "fresh_ranked.parquet", "isdb_ranked.parquet")]
    paths += [folder / f for folder in BASE.values() for f in ("replay_ranked.csv", "replay_audit.json")
              if (folder / f).is_file()]
    payload = dict(references={p: len(rows) for p, rows in refs.items()}, summary=summary, rows=result,
                   sha256={str(p.relative_to(ROOT)): sha(p) for p in paths})
    (HERE / "census.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
