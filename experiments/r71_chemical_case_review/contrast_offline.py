"""Describe the frozen offline predictions against the completed R71 evaluation."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFLINE = ROOT / "offline"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    freeze = load(ROOT / "FREEZE.json")
    for file, sha in freeze["offline_files"].items():
        assert digest(ROOT / file) == sha
    evaluation = load(ROOT / "evaluation_v1/case_results.json")
    assert evaluation["freeze_sha256"] == digest(ROOT / "FREEZE.json")
    labels = {row["case_id"]: row for row in evaluation["records"]}
    library = load(OFFLINE / "cards.json")["cards"]
    predictions = load(OFFLINE / "predictions.json")
    assert len(labels) == len(predictions["rows"]) == len({r["case_id"] for r in predictions["rows"]}) == 40
    cases = {}
    counts = Counter(tested=0, issued=0, correct=0, original_errors_correct=0,
                     mass_only_issued=0, mass_only_correct=0, mass_only_original_errors_correct=0,
                     mass_only_disagrees=0, outside25_correct=0)
    for row in predictions["rows"]:
        case = row["case_id"]
        pred = row["result"]
        truth = labels[case]
        path = ROOT / "packets" / f"{case}_spectra_full.json"
        assert digest(path) == row["query_sha256"]
        observations = load(path)["spectra"]
        masses = [s["precursor_mz"] - 1.007276466621 for s in observations
                  if s["adduct"] == "[M+H]+" and s["ionization_mode"] == "positive"]
        by_mass = [c["metric_key"] for c in library
                   if any(abs(x - c["exact_mass_da"]) <= c["exact_mass_da"] * 1e-5 for x in masses)]
        mass_key = by_mass[0] if len(by_mass) == 1 else None
        counts["tested"] += 1
        counts["mass_only_disagrees"] += mass_key != pred["key"]
        counts["mass_only_issued"] += bool(mass_key)
        counts["mass_only_correct"] += mass_key == truth["true_metric_key"]
        counts["mass_only_original_errors_correct"] += mass_key == truth["true_metric_key"] and not truth["baseline_top1"]
        ok = pred["key"] == truth["true_metric_key"]
        counts["issued"] += pred["status"] == "matched"
        counts["correct"] += ok
        counts["original_errors_correct"] += ok and not truth["baseline_top1"]
        counts["outside25_correct"] += ok and not truth["truth_in_baseline_top25"]
        observed = ""
        if pred["spectra"]:
            spectrum = pred["spectra"][0]
            peaks = ", ".join(f'{v["observed_mz"]:.3f}' for v in spectrum["products"])
            ce = observations[spectrum["spectrum_index"]]["collision_energy_ev"]
            observed = f'{spectrum["precursor_mz"]:.4f} → {peaks} ({"/".join(map(str, ce))} eV)'
        cases[case] = dict(name=pred["name"], status="hit" if ok else
                           ("wrong" if pred["status"] == "matched" else "abstain"),
                           observed=observed, mass_only_key=mass_key, mass_only_n=len(by_mass))
    result = {**counts, "card_count": len(library), "cases": cases}
    (ROOT / "offline_score.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(dict(counts))


if __name__ == "__main__":
    main()
