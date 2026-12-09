"""Run a paired reranking comparison on the historical R10 MIDX baseline."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.nn import functional as F

from compare_heads import ADDUCTS, FINGERPRINT, cluster_interval, features, identity, metrics, model, rr


SEEDS = (1701, 1702, 1703)
WEIGHT = .20
EPOCHS = 40
BATCH = 16


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def structure(smiles):
    key, scaffold, canonical = identity(smiles)
    molecule = Chem.MolFromSmiles(smiles)
    raw_scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
    mass = rdMolDescriptors.CalcExactMolWt(molecule)
    return key, frozenset((scaffold, raw_scaffold)), mass, FINGERPRINT.GetFingerprintAsNumPy(canonical)


def load_exact_lists(path, historical):
    with path.open(encoding="utf-8", newline="") as file:
        rows = {row["molecule_id"]: row["smiles"].split(";") for row in csv.DictReader(file)}
    assert set(rows) == set(historical["ids"])
    result = {}
    for key, expected in zip(historical["ids"], historical["baseline"], strict=True):
        candidates = [structure(smiles) for smiles in rows[key]]
        assert [candidate[0] for candidate in candidates] == expected, f"MIDX order differs for {key}"
        assert len({candidate[0] for candidate in candidates}) == len(candidates) <= 25
        result[key] = candidates
    return result


def select_spectra(path):
    encoded = defaultdict(list)
    windows = defaultdict(list)
    for row in pq.read_table(path).to_pylist():
        adduct = row["adduct"]
        if adduct not in ADDUCTS:
            continue
        spectrum = features(row)
        if spectrum is None:
            continue
        key = row["molecule_id"]
        encoded[key].append(spectrum)
        observed = row["precursor_mz"]
        windows[key].append((observed - ADDUCTS[adduct], observed * 20e-6))
    return {key: np.mean(spectra, axis=0) for key, spectra in encoded.items()}, windows


def train_examples(calibration, confirmation, candidates, spectra, windows, protected):
    denied_keys = {row["key"] for row in confirmation}
    denied_scaffolds = {row["scaffold"] for row in confirmation}
    for row in confirmation:
        denied_scaffolds.update(structure(row["smiles"])[1])
    all_examples = []
    for row in calibration:
        key = row["molecule_id"]
        truth = row["key"]
        if key not in spectra or protected[key] or truth in denied_keys:
            continue
        eligible = [(candidate[0], candidate[2], candidate[3]) for candidate in candidates[key]
                    if candidate[0] not in denied_keys and candidate[1].isdisjoint(denied_scaffolds)]
        keys = [candidate[0] for candidate in eligible]
        if truth not in keys or len(keys) < 2:
            continue
        in_window = np.array([any(abs(mass - center) <= radius for center, radius in windows[key])
                              for _, mass, _ in eligible])
        positive = keys.index(truth)
        all_examples.append((row, spectra[key], np.stack([candidate[2] for candidate in eligible]),
                             positive, in_window))
    return all_examples


def bundle(examples):
    width = max(len(example[2]) for example in examples)
    length = len(examples)
    x = torch.tensor(np.stack([example[1] for example in examples]))
    candidates = torch.zeros((length, width, examples[0][2].shape[1]), dtype=torch.float32)
    eligible = torch.zeros((length, width), dtype=torch.bool)
    in_window = torch.zeros_like(eligible)
    positive = torch.tensor([example[3] for example in examples])
    for index, (_, _, fingerprints, _, mask) in enumerate(examples):
        candidates[index, :len(fingerprints)] = torch.tensor(fingerprints)
        eligible[index, :len(fingerprints)] = True
        in_window[index, :len(fingerprints)] = torch.tensor(mask)
    usable = in_window[torch.arange(length), positive] & (in_window.sum(dim=1) >= 2)
    return x, candidates, eligible, in_window, positive, usable


def fit(batch, seed, arm):
    x, candidates, eligible, in_window, positive, usable = batch
    target = candidates[torch.arange(len(x)), positive]
    net = model(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        for indices in np.array_split(rng.permutation(len(x)), (len(x) + BATCH - 1) // BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = net(x[indices])
            loss = F.binary_cross_entropy_with_logits(logits, target[indices])
            if arm == "contrastive":
                scores = torch.bmm(candidates[indices], logits.unsqueeze(-1)).squeeze(-1) / 4
                loss = F.cross_entropy(scores.masked_fill(~eligible[indices], -torch.inf), positive[indices])
            if arm == "bce_window" and usable[indices].any():
                local = usable[indices]
                chosen = indices[local.numpy()]
                scores = torch.bmm(candidates[chosen], logits[local].unsqueeze(-1)).squeeze(-1) / 4
                window_loss = F.cross_entropy(scores.masked_fill(~in_window[chosen], -torch.inf), positive[chosen])
                loss = loss + .1 * window_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {arm}")
            loss.backward()
            optimizer.step()
    return net.eval()


def baseline_rank(candidate_keys, label):
    return candidate_keys.index(label) + 1 if label in candidate_keys else 0


def calculate_rankings(candidates, spectra, protected, models):
    result = {arm: {"fused": {}, "direct": {}} for arm in models}
    with torch.inference_mode():
        for key, structures in candidates.items():
            keys = [candidate[0] for candidate in structures]
            if key in spectra and not protected[key]:
                x = torch.tensor(spectra[key])
                fingerprints = torch.tensor(np.stack([candidate[3] for candidate in structures])).float()
            for arm, nets in models.items():
                if key not in spectra or protected[key]:
                    for method in result[arm]:
                        result[arm][method][key] = keys
                    continue
                logits = torch.stack([net(x) for net in nets]).mean(dim=0)
                scores = (fingerprints @ logits).numpy()
                order = np.argsort(-scores, kind="stable")
                original = np.arange(1, len(keys) + 1)
                learned = np.empty_like(order)
                learned[order] = original
                fused = (1 - WEIGHT) / (3 + original) + WEIGHT / (3 + learned)
                result[arm]["fused"][key] = [keys[i] for i in np.argsort(-fused, kind="stable")]
                result[arm]["direct"][key] = [keys[i] for i in order]
    return result


def evaluate(predictions, confirmation, original):
    scaffolds = [row["scaffold"] for row in confirmation]
    ranks = {method: {"original": original} for method in ("fused", "direct")}
    summaries = {}
    for method, arms in ranks.items():
        for arm in predictions:
            arms[arm] = [baseline_rank(predictions[arm][method][row["molecule_id"]], row["key"])
                         for row in confirmation]
            assert all((a > 0) == (b > 0) for a, b in zip(original, arms[arm], strict=True))
        summaries[method] = {"arms": {arm: metrics(values) for arm, values in arms.items()}, "paired": {}}
        for alternative in ("bce", "original", "bce_window"):
            if alternative not in arms:
                continue
            treatment, control = arms["contrastive"], arms[alternative]
            delta = rr(treatment) - rr(control)
            summaries[method]["paired"][f"contrastive_minus_{alternative}"] = {
                "mrr25_delta": float(np.mean(delta)),
                "mrr25_scaffold_bootstrap_95ci": cluster_interval(scaffolds, delta),
                "queries_improved": int(np.count_nonzero(delta > 0)),
                "queries_worsened": int(np.count_nonzero(delta < 0)),
                "top1_gained": sum(a == 1 and b != 1 for a, b in zip(treatment, control)),
                "top1_lost": sum(b == 1 and a != 1 for a, b in zip(treatment, control)),
            }
    return summaries, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("baseline/historical_r10_inputs"))
    parser.add_argument("--historical", type=Path, default=Path("baseline/historical_r10_outputs"))
    parser.add_argument("--output", type=Path, default=Path("exp02"))
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    label_path = args.inputs / "labels.json"
    spectra_path = args.inputs / "queries.parquet"
    csv_path = args.historical / "r10_baseline_0479.csv"
    ranking_path = args.historical / "r10_ranked_predictions.json"
    historical = read_json(ranking_path)
    labels = read_json(label_path)
    calibration = [row for row in labels if row["split"] == "calibration"]
    confirmation = [row for row in labels if row["split"] == "confirmation"]
    assert len(calibration) == 128 and len(confirmation) == 384
    assert {row["scaffold"] for row in calibration}.isdisjoint(row["scaffold"] for row in confirmation)
    assert {row["key"] for row in calibration}.isdisjoint(row["key"] for row in confirmation)
    assert {row["molecule_id"] for row in labels} == set(historical["ids"])

    candidates = load_exact_lists(csv_path, historical)
    protected = dict(zip(historical["ids"], historical["protected"], strict=True))
    spectra, windows = select_spectra(spectra_path)
    examples = train_examples(calibration, confirmation, candidates, spectra, windows, protected)
    original = [baseline_rank([candidate[0] for candidate in candidates[row["molecule_id"]]], row["key"])
                for row in confirmation]
    historical_metrics = {row["molecule_id"]: row["baseline"]
                          for row in read_json(args.historical / "r10_per_query.json")}
    assert all(historical_metrics[row["molecule_id"]] == value
               for row, value in zip(confirmation, rr(original), strict=True))
    groups = len({example[0]["scaffold"] for example in examples})
    report = {
        "baseline": "MIDX 0.479 R10",
        "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (label_path, spectra_path, csv_path, ranking_path)},
        "calibration_structures": len(calibration), "calibration_eligible": len(examples),
        "calibration_eligible_scaffolds": groups, "confirmation_structures": len(confirmation),
        "confirmation_protected": sum(protected[row["molecule_id"]] for row in confirmation),
        "confirmation_retrieved": sum(value > 0 for value in original),
        "confirmation_mrr25_upper_bound": sum(value > 0 for value in original) / len(confirmation),
        "original": metrics(original),
    }
    report_path = args.output / "r10_metrics.json"
    if len(examples) < 64 or groups < 32:
        report["decision"] = "coverage_only"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return

    batch = bundle(examples)
    window_eligible = int(batch[-1].sum())
    arms = ["bce", "contrastive", *(["bce_window"] if window_eligible >= 32 else [])]
    report.update(decision="trained", calibration_window_eligible=window_eligible,
                  epochs=EPOCHS, seeds=list(SEEDS), fusion_weight=WEIGHT)
    print(f"{len(examples)} eligible calibration queries / {groups} scaffolds; {window_eligible} mass-window controls",
          flush=True)
    models = {}
    for arm in arms:
        models[arm] = [fit(batch, seed, arm) for seed in SEEDS]
        print(f"Fitted {arm}", flush=True)
    rankings = calculate_rankings(candidates, spectra, protected, models)
    rankings_path = args.output / "r10_reranked.json"
    rankings_path.write_text(json.dumps(rankings, separators=(",", ":")) + "\n", encoding="utf-8")
    report["confirmation"], all_ranks = evaluate(rankings, confirmation, original)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "r10_ranks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "query_id", "scaffold", "original", *arms])
        for method, ranks in all_ranks.items():
            for index, row in enumerate(confirmation):
                writer.writerow([method, row["molecule_id"], row["scaffold"], ranks["original"][index],
                                 *(ranks[arm][index] for arm in arms)])
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
