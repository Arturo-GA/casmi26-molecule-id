"""Time 192 hash-selected catalogue structures on the authorized local GPU."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
BANK = ROOT.parents[1] / "data" / "ice"
EDGES = (0, 300, 500, 700, 900, 1200, float("inf"))
ALLOC = (34, 62, 36, 24, 20, 16)
CES = (20.0, 40.0, 60.0)
ADDUCT, INSTRUMENT = "[M+H]+", "QTOF"


def choose(masses, offsets):
    ids = []
    for begin, end, count in zip(EDGES[:-1], EDGES[1:], ALLOC, strict=True):
        band = np.flatnonzero((masses >= begin) & (masses < end))
        assert count % 2 == 0
        # A proportional sample in each band with a minimum of two archived gaps if present.
        missing = band[offsets[band + 1] == offsets[band]]
        covered = band[offsets[band + 1] > offsets[band]]
        n_missing = min(len(missing), max(min(2, len(missing)), round(count * len(missing) / len(band))))
        order = lambda ix: sha256(f"ice-local-bench-v1:{ix}".encode()).digest()
        selected = [(int(i), True) for i in sorted(covered, key=order)[:count - n_missing]]
        selected += [(int(i), False) for i in sorted(missing, key=order)[:n_missing]]
        assert len(selected) == count
        ids.append(selected)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seconds", type=float, default=360)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "site"))
    import torch
    import ice_runner as runner

    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = "cuda:0"
    before = time.perf_counter()
    log = runner.Log(False)
    version = runner.setup_env(SimpleNamespace(pkg=str(ROOT), site="none", any_rdkit=False), log)
    parity = json.loads((ROOT / "public_weights_parity.json").read_bytes())
    weights = {}
    for component in ("gen", "inten"):
        with (ROOT / "ckpt" / f"{component}.pt").open("rb") as handle:
            weights[component] = file_digest(handle, "sha256").hexdigest()
        assert weights[component] == parity["components"][component]["kaggle_sha256"]
    model = runner.load_model(str(ROOT), device, log)
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - before
    masses = np.load(BANK / "par_mass.npy", mmap_mode="r")
    offsets = np.load(BANK / "par_off.npy", mmap_mode="r")
    smiles = json.loads((BANK / "par_smiles.json").read_bytes())
    selected = choose(masses, offsets)
    records = [[dict(index=i, previously_covered=covered, smiles=smiles[i], neutral_mass=float(masses[i]))
                for i, covered in group] for group in selected]
    inputs = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
    (ROOT / "rtx_benchmark_inputs.json").write_bytes(inputs)
    result = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, rdkit=version,
                  allocation=ALLOC, charge=ADDUCT, instrument=INSTRUMENT, ces=CES,
                  base_batch_size=args.batch_size, threads=torch.get_num_threads(),
                  source_weights_sha256=weights, official_msg_all_zip_sha256=parity["authors_archive_sha256"],
                  inputs_sha256=sha256(inputs).hexdigest(), setup_seconds=setup_seconds, bands=[])
    predictor = runner.Predictor(model, device, args.batch_size, log)
    warm = next(s for s in smiles if len(s) > 9 and s not in {r["smiles"] for band in records for r in band}
                and runner.smiles_ok(s)[0])
    assert predictor.predict({(warm, ADDUCT, INSTRUMENT, ce) for ce in CES}, time.time() + 30)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    deadline = time.time() + args.seconds
    for j, band in enumerate(records):
        torch.cuda.synchronize()
        started = time.perf_counter()
        precheck = {record["smiles"]: runner.smiles_ok(record["smiles"]) for record in band}
        accepted = {s for s, (ok, _) in precheck.items() if ok}
        jobs = {(s, ADDUCT, INSTRUMENT, ce) for s in accepted for ce in CES}
        complete = predictor.predict(jobs, deadline)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        stored = jobs & predictor.cache.keys()
        completed = {s for s in accepted if all(predictor.cache.get((s, ADDUCT, INSTRUMENT, ce)) is not None for ce in CES)}
        detail = dict(mass_band=[EDGES[j], None if j == len(ALLOC) - 1 else EDGES[j + 1]],
                      structures=len(band), previously_covered=sum(r["previously_covered"] for r in band),
                      accepted=len(accepted), rejected={s: why for s, (ok, why) in precheck.items() if not ok},
                      theoretical_jobs=len(band) * 3, attempted=len(stored),
                      completed_structures=len(completed), returned_profiles=sum(predictor.cache[k] is not None for k in stored),
                      finished=complete, seconds=seconds, floor_structures_per_second=len(band) / seconds)
        result["bands"].append(detail)
        print({k: v for k, v in detail.items() if k != "rejected"}, flush=True)
        if not complete:
            break
    result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  total_device_bytes=torch.cuda.get_device_properties(0).total_memory)
    (ROOT / "rtx_benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
