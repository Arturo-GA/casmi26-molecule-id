"""Compare BCE and mass-window retrieval on held-out Enveda NP structures."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch import nn
from torch.nn import functional as F


PROTON = 1.007276466621
WATER = 18.010564684
ADDUCTS = {
    "[M+H]+": PROTON,
    "[M-H]-": -PROTON,
    "[M+Na]+": 22.989220702,
    "[M+K]+": 38.963157907,
    "[M+NH4]+": 18.033825553,
    "[M+Cl]-": 34.969401262,
    "[M+CH2O2-H]-": 46.005479304 - PROTON,
    "[M-H2O+H]+": PROTON - WATER,
    "[M-2H2O+H]+": PROTON - 2 * WATER,
    "[M-H2O-H]-": -PROTON - WATER,
}
BINS = 800
BITS = 512
ENUMERATOR = rdMolStandardize.TautomerEnumerator()
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)


@dataclass(frozen=True)
class Spectrum:
    precursor: float
    adduct: str
    feature: np.ndarray


@dataclass(frozen=True)
class Query:
    key: str
    scaffold: str
    spectra: tuple


@lru_cache(maxsize=None)
def identity(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Unreadable SMILES: {smiles}")
    Chem.RemoveStereochemistry(molecule)
    molecule = ENUMERATOR.Canonicalize(molecule)
    key = Chem.MolToInchiKey(molecule)[:14]
    if not key:
        raise ValueError(f"No InChIKey: {smiles}")
    return key, MurckoScaffold.MurckoScaffoldSmiles(mol=molecule), molecule


def describe_structure(smiles):
    try:
        key, scaffold, molecule = identity(smiles)
    except ValueError:
        return None
    return key, scaffold, FINGERPRINT.GetFingerprintAsNumPy(molecule)


def initialize_chemistry_worker():
    RDLogger.DisableLog("rdApp.*")


def stable_order(key):
    return hashlib.blake2b(key.encode(), digest_size=16).digest()


def features(row):
    precursor = row["precursor_mz"]
    masses = np.asarray(row["ms2_mzs"], dtype=float)
    intensities = np.asarray(row["ms2_normalized_intensities"], dtype=float)
    if masses.ndim != 1 or masses.shape != intensities.shape or not precursor or not np.isfinite(precursor):
        return None
    valid = np.isfinite(masses) & np.isfinite(intensities) & (masses > 0) & (intensities > 0)
    if valid.sum() < 5:
        return None
    masses, intensities = masses[valid], intensities[valid]
    intensity = np.sqrt(intensities / intensities.max())
    values = np.zeros(2 * BINS + len(ADDUCTS) + 1, dtype=np.float32)
    for index, signal in enumerate((masses, precursor - masses)):
        inside = (signal >= 0) & (signal < BINS)
        bins = signal[inside].astype(np.int32) + index * BINS
        np.maximum.at(values, bins, intensity[inside])
    values[2 * BINS + tuple(ADDUCTS).index(row["adduct"])] = 1
    values[-1] = precursor / 500
    return values


def load_queries(train_path, limit):
    parquet = pq.ParquetFile(train_path)
    meta = parquet.read(columns=["ingest_lib", "inchikey14", "normalized_smiles"])
    keys_by_source = {}
    for source in ("enveda-np-examples", "enveda-180"):
        rows = meta.filter(pc.equal(meta["ingest_lib"], source))
        pairs = {}
        for key, smiles in zip(rows["inchikey14"].to_pylist(), rows["normalized_smiles"].to_pylist()):
            if key and smiles and "." not in smiles:
                pairs.setdefault(key, smiles)
        keys_by_source[source] = pairs

    heldout = {key: identity(smiles)[:2] for key, smiles in keys_by_source["enveda-np-examples"].items()}
    test_keys = {key for key, _ in heldout.values()}
    test_scaffolds = {scaffold for _, scaffold in heldout.values()}
    fit = {}
    fit_keys = set()
    options = keys_by_source["enveda-180"]
    for plain in sorted(options.keys() - heldout.keys(), key=stable_order):
        try:
            key, scaffold, _ = identity(options[plain])
        except ValueError:
            continue
        if key not in test_keys and key not in fit_keys and scaffold not in test_scaffolds:
            fit_keys.add(key)
            fit[plain] = (key, scaffold)
            if len(fit) == limit:
                break
    assert fit_keys.isdisjoint(test_keys)
    assert {scaffold for _, scaffold in fit.values()}.isdisjoint(test_scaffolds)
    print(f"{len(fit)} preselected fit structures; {len(test_keys)} NP structures", flush=True)

    views = {"enveda-180": {}, "enveda-np-examples": {}}
    wanted = pa.array(sorted(fit.keys() | heldout.keys()))
    columns = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for batch in parquet.iter_batches(columns=columns, batch_size=16384):
        filtered = batch.filter(pc.is_in(batch["inchikey14"], value_set=wanted))
        filtered = filtered.filter(pc.is_in(filtered["adduct"], value_set=pa.array(list(ADDUCTS))))
        for row in filtered.to_pylist():
            source, plain = row["ingest_lib"], row["inchikey14"]
            selection = fit if source == "enveda-180" else heldout
            if source not in views or plain not in selection:
                continue
            label = selection[plain]
            spectra = views[source].setdefault(label, [])
            cap = 1 if source == "enveda-180" else 3
            if len(spectra) >= cap:
                continue
            feature = features(row)
            if feature is not None:
                spectra.append(Spectrum(row["precursor_mz"], row["adduct"], feature))

    def build(source):
        return [Query(key, scaffold, tuple(spectra))
                for (key, scaffold), spectra in sorted(views[source].items()) if spectra]

    fit_queries, test_queries = build("enveda-180"), build("enveda-np-examples")
    print(f"{len(fit_queries)} fit and {len(test_queries)} NP structures with usable spectra", flush=True)
    return fit_queries, test_queries, test_keys, test_scaffolds


class Catalogue:
    def __init__(self, path):
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.masses = np.array([float(row["exact_mass"]) for row in rows])
        self.smiles = [row["smiles"] for row in rows]
        self.index = {}
        self.fingerprints = []
        self.representations = {}
        assert np.all(self.masses[1:] >= self.masses[:-1])

    def bounds(self, spectrum, ppm):
        mass = spectrum.precursor - ADDUCTS[spectrum.adduct]
        tolerance = spectrum.precursor * ppm * 1e-6
        low = self.masses.searchsorted(mass - tolerance, side="left")
        high = self.masses.searchsorted(mass + tolerance, side="right")
        return mass, low, high

    def precompute(self, fit, test, workers):
        needed = np.zeros(len(self.masses), dtype=bool)
        for queries, ppm in ((fit, 10), (test, 20)):
            for query in queries:
                for spectrum in query.spectra:
                    _, low, high = self.bounds(spectrum, ppm)
                    needed[low:high] = True
        positions = np.flatnonzero(needed)
        smiles = (self.smiles[position] for position in positions)
        print(f"{len(positions)} representations in observed windows", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_chemistry_worker) as executor:
            descriptions = executor.map(describe_structure, smiles, chunksize=128)
            for count, (position, description) in enumerate(zip(positions, descriptions), 1):
                if description is not None:
                    self.representations[position] = description
                if count % 10000 == 0:
                    print(f"Canonicalized {count}/{len(positions)} representations", flush=True)

    def pool(self, spectra, ppm, excluded_keys=(), excluded_scaffolds=()):
        best_error = {}
        for spectrum in spectra:
            mass, low, high = self.bounds(spectrum, ppm)
            for position in range(low, high):
                label = self.representations.get(position)
                if label is None:
                    continue
                key, scaffold, fingerprint = label
                if key not in self.index:
                    self.index[key] = len(self.fingerprints)
                    self.fingerprints.append(fingerprint)
                if key in excluded_keys or scaffold in excluded_scaffolds:
                    continue
                error = abs(self.masses[position] - mass) * 1e6 / spectrum.precursor
                best_error[key] = min(error, best_error.get(key, float("inf")))
        keys = sorted(best_error)
        return (keys, np.array([self.index[k] for k in keys], dtype=np.int64),
                np.array([best_error[k] for k in keys]))


def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2 * BINS + len(ADDUCTS) + 1, 192), nn.ReLU(), nn.Linear(192, BITS))


def train(features, pools, labels, fingerprints, seed, contrastive, epochs):
    net = model(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    generator = np.random.default_rng(seed)
    positives = torch.tensor([pool[label] for pool, label in zip(pools, labels)])
    targets = fingerprints[positives].float()
    for epoch in range(epochs):
        loss_total = 0
        for positions in np.array_split(generator.permutation(len(pools)), (len(pools) + 47) // 48):
            optimizer.zero_grad(set_to_none=True)
            logits = net(features[positions])
            if contrastive:
                windows = [pools[i] for i in positions]
                length = max(map(len, windows))
                candidates = np.zeros((len(windows), length), dtype=np.int64)
                valid = np.zeros_like(candidates, dtype=bool)
                for row, indices in enumerate(windows):
                    candidates[row, :len(indices)] = indices
                    valid[row, :len(indices)] = True
                scores = torch.bmm(fingerprints[candidates].float(), logits.unsqueeze(-1)).squeeze(-1)
                scores = (scores / 4).masked_fill(~torch.from_numpy(valid), float("-inf"))
                loss = F.cross_entropy(scores, torch.tensor(labels[positions]))
            else:
                loss = F.binary_cross_entropy_with_logits(logits, targets[positions])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(positions)
        arm = "contrastive" if contrastive else "bce"
        print(f"{arm} seed {seed} epoch {epoch + 1}: loss {loss_total / len(pools):.5f}", flush=True)
    return net.eval()


def rank(scores, label):
    if label is None:
        return 0
    order = np.argsort(-scores, kind="stable")
    return int(np.flatnonzero(order == label)[0] + 1)


def rr(ranks):
    return np.array([1 / r if 0 < r <= 25 else 0 for r in ranks])


def metrics(ranks):
    ranks = np.array(ranks)
    return {
        "mrr25": float(rr(ranks).mean()), "top1": int(np.count_nonzero(ranks == 1)),
        "recall25": int(np.count_nonzero((ranks > 0) & (ranks <= 25))),
    }


def cluster_interval(scaffolds, differences):
    clusters = {}
    for scaffold, difference in zip(scaffolds, differences):
        clusters.setdefault(scaffold, []).append(difference)
    totals = np.array([sum(cluster) for cluster in clusters.values()])
    counts = np.array([len(cluster) for cluster in clusters.values()])
    sampled = np.random.default_rng(5391).integers(0, len(clusters), (5000, len(clusters)))
    return np.quantile(totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1), [0.025, 0.975]).tolist()


def evaluate(models, queries, pools, fingerprints):
    rankings = {"mass": [], **{arm: [] for arm in models}}
    with torch.inference_mode():
        for query, (keys, indices, errors) in zip(queries, pools):
            x = torch.tensor(np.stack([s.feature for s in query.spectra]))
            candidates = fingerprints[indices].float()
            scores = {"mass": -errors}
            for arm, nets in models.items():
                logits = torch.stack([net(x).mean(dim=0) for net in nets]).mean(dim=0)
                scores[arm] = (candidates @ logits).numpy()
            label = keys.index(query.key) if query.key in keys else None
            for arm, candidate_scores in scores.items():
                rankings[arm].append(rank(candidate_scores, label))
    return rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fit", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1701, 1702, 1703])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    fit_queries, test_queries, test_keys, test_scaffolds = load_queries(args.train, args.fit)
    catalogue = Catalogue(args.catalogue)
    catalogue.precompute(fit_queries, test_queries, args.workers)
    fit_features, fit_pools, fit_labels = [], [], []
    skip = Counter()
    for i, query in enumerate(fit_queries, 1):
        keys, indices, _ = catalogue.pool(query.spectra, 10, test_keys, test_scaffolds)
        if query.key not in keys:
            skip["truth_outside_pool"] += 1
        elif len(keys) < 2:
            skip["no_negative"] += 1
        else:
            fit_features.append(query.spectra[0].feature)
            fit_pools.append(indices)
            fit_labels.append(keys.index(query.key))
        if i % 1000 == 0:
            print(f"Prepared {i} fit windows", flush=True)
    print(f"Training on {len(fit_labels)} windows: {dict(skip)}", flush=True)
    assert len(fit_labels) > 0

    test_pools = {ppm: [catalogue.pool(query.spectra, ppm) for query in test_queries] for ppm in (10, 20)}
    fingerprints = torch.tensor(np.stack(catalogue.fingerprints))
    x_fit = torch.tensor(np.stack(fit_features))
    fit_labels = np.array(fit_labels)
    models = {arm: [train(x_fit, fit_pools, fit_labels, fingerprints, seed, arm == "contrastive", args.epochs)
                    for seed in args.seeds] for arm in ("bce", "contrastive")}

    stats = {
        "rdkit": rdBase.rdkitVersion, "torch": torch.__version__,
        "seeds": args.seeds, "epochs_per_seed": args.epochs,
        "catalogue_size": len(catalogue.smiles), "fit_windows": len(fit_pools),
        "fit_exclusions": dict(skip), "fit_candidates_median": float(np.median([len(p) for p in fit_pools])),
        "test_structures": len(test_queries), "test_scaffolds": len({q.scaffold for q in test_queries}),
        "test_spectra": sum(len(q.spectra) for q in test_queries), "test": {},
    }
    with (args.output / "ranks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["ppm", "key", "scaffold", "spectra", "candidates", "mass_rank", "bce_rank", "contrastive_rank"])
        for ppm, pools in test_pools.items():
            ranks = evaluate(models, test_queries, pools, fingerprints)
            individual = [evaluate({arm: [nets[index]] for arm, nets in models.items()},
                                   test_queries, pools, fingerprints)
                          for index in range(len(args.seeds))]
            differences = rr(ranks["contrastive"]) - rr(ranks["bce"])
            mass_differences = rr(ranks["contrastive"]) - rr(ranks["mass"])
            scaffold_labels = [q.scaffold for q in test_queries]
            stats["test"][ppm] = {
                **{arm: metrics(arm_ranks) for arm, arm_ranks in ranks.items()},
                "coverage": int(np.count_nonzero(ranks["mass"])),
                "median_candidates": float(np.median([len(pool[0]) for pool in pools])),
                "mrr25_delta": float(differences.mean()),
                "mrr25_delta_scaffold_bootstrap_95ci": cluster_interval(scaffold_labels, differences),
                "mrr25_delta_by_seed": [float((rr(r["contrastive"]) - rr(r["bce"])).mean()) for r in individual],
                "mrr25_delta_vs_mass": float(mass_differences.mean()),
                "mrr25_delta_vs_mass_scaffold_bootstrap_95ci": cluster_interval(scaffold_labels, mass_differences),
                "top1_gains": sum(c == 1 and b != 1 for c, b in zip(ranks["contrastive"], ranks["bce"])),
                "top1_losses": sum(b == 1 and c != 1 for c, b in zip(ranks["contrastive"], ranks["bce"])),
            }
            for index, query in enumerate(test_queries):
                writer.writerow([ppm, query.key, query.scaffold, len(query.spectra), len(pools[index][0]),
                                 *(ranks[arm][index] for arm in ("mass", "bce", "contrastive"))])
    (args.output / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    torch.save({arm: [net.state_dict() for net in nets] for arm, nets in models.items()}, args.output / "heads.pt")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
