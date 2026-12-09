"""Compare a small deterministic CPU replay of public ICEBERG to the bank."""

import ast
import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
import lzma
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
G1 = DATA / "ice_provenance/casmi26-parent-evidence-g1/casmi26-parent-evidence-g1.ipynb"
CES = (20.0, 40.0, 60.0)
ADDUCT, INSTRUMENT = "[M+H]+", "QTOF"
MASS_EDGES = (100, 250, 400, 550, 700, 900)


def source_set():
    cells = json.loads(G1.read_bytes())["cells"]
    tree = ast.parse("".join(cells[0]["source"]))
    names = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("SMILES_B85", "SMILES_SHA"):
                names[name] = ast.literal_eval(node.value)
    raw = lzma.decompress(base64.b85decode(names["SMILES_B85"]))
    assert sha256(raw).hexdigest() == names["SMILES_SHA"]
    return set(json.loads(raw))


def sample(bank):
    masses = np.load(bank / "par_mass.npy", mmap_mode="r")
    offs = np.load(bank / "par_off.npy", mmap_mode="r")
    mz = np.load(bank / "par_mz.npy", mmap_mode="r")
    weights = np.load(bank / "par_w.npy", mmap_mode="r")
    smiles = json.loads((bank / "par_smiles.json").read_bytes())
    older = source_set()
    selected = {}
    for index in np.flatnonzero(np.diff(offs) > 10):
        mass = float(masses[index])
        bucket = int(np.searchsorted(MASS_EDGES, mass, side="right")) - 1
        if bucket < 0 or bucket >= len(MASS_EDGES) - 1:
            continue
        name = smiles[index]
        if not 10 <= len(name) <= 130:
            continue
        stratum = (bucket, name in older)
        nonce = sha256(f"ice-replay-v1:{index}".encode()).hexdigest()
        current = selected.get(stratum)
        if current is None or nonce < current[0]:
            selected[stratum] = (nonce, int(index), name, mass)
    records = []
    for stratum, (_, index, name, mass) in sorted(selected.items()):
        begin, end = offs[index:index + 2]
        records.append((stratum, index, name, mass, mz[begin:end], weights[begin:end]))
    return records


def compare(record, specs, mode):
    _, _, _, mass, expected_mz, expected_weight = record
    channels = defaultdict(list)
    for mz, weight in specs:
        ii = np.round(mz * 100).astype(int)
        for bin_id, value in zip(ii, weight, strict=True):
            if bin_id / 100 < mass + 1.007276466621 - 1.5:
                channels[int(bin_id)].append(float(value))
    aggregate, exponent = mode
    combine = sum if aggregate == "sum" else max
    simulated = {bin_id: combine(values) ** exponent for bin_id, values in channels.items()}
    simulated = dict(sorted(simulated.items(), key=lambda item: (-item[1], item[0]))[:60])
    observed = dict(zip(np.round(expected_mz * 100).astype(int), expected_weight, strict=True))
    shared = observed.keys() & simulated.keys()
    norm = np.linalg.norm(list(simulated.values()))
    dot = sum(observed[i] * simulated[i] for i in shared)
    return dict(bins_same=len(shared), stored_bins=len(observed), replay_bins=len(simulated),
                cosine=float(dot / norm) if norm else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    manifest = json.loads((package / "MANIFEST.json").read_bytes())
    for name, entry in manifest["files"].items():
        if name != "dataset-metadata.json":
            path = package / name
            assert path.stat().st_size == entry["bytes"]
            assert sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    sys.path.insert(0, str(package))
    sys.path.insert(0, str(args.site.resolve()))
    import ice_runner as runner
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    log = runner.Log(False)
    version = runner.setup_env(SimpleNamespace(pkg=str(package), site="none", any_rdkit=False), log)
    model = runner.load_model(str(package), "cpu", log)
    records = sample(DATA / "ice")
    predictor = runner.Predictor(model, "cpu", 8, log)
    jobs = {(record[2], ADDUCT, INSTRUMENT, ce) for record in records for ce in CES}
    assert predictor.predict(jobs, time.time() + 220)
    modes = [(agg, power) for agg in ("sum", "max") for power in (0.5, 1.0)]
    outputs = []
    for record in records:
        (bucket, in_g1), index, smiles, mass, _, _ = record
        specs = [predictor.cache[(smiles, ADDUCT, INSTRUMENT, ce)] for ce in CES]
        output = dict(index=index, in_historical_g1_input=in_g1, mass=mass,
                      mass_bin=[MASS_EDGES[bucket], MASS_EDGES[bucket + 1]],
                      predicted_lengths=[None if s is None else len(s[0]) for s in specs])
        if all(spec is not None for spec in specs):
            output["comparisons"] = {f"{a}_{p:g}": compare(record, specs, (a, p)) for a, p in modes}
        outputs.append(output)
    result = dict(platform="cpu", rdkit=version, torch=torch.__version__, ces=CES,
                  package_model=manifest["model"], package_sha256={
                      path: manifest["files"][path]["sha256"] for path in ("ckpt/gen.pt", "ckpt/inten.pt", "ice_runner.py")},
                  matched_build_receipt=False, results=outputs)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {len(outputs)} spectra on CPU with RDKit {version}", flush=True)


if __name__ == "__main__":
    main()
