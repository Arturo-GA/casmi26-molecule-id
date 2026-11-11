"""Capacity diagnostic on existing fit/validation only; no training or held labels."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import collections
import datetime
import hashlib
import json
from pathlib import Path
import time
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
R31 = ROOT / "experiments/r31_spectrum_structure_pilot"


def main():
    started = time.monotonic()
    dest = OUT / "representation_capacity.json"
    assert not dest.exists(), "Keep the completed diagnostic immutable"
    fp = np.load(R31 / "inputs/fingerprints.npy")
    desc = np.load(R31 / "inputs/descriptors.npy")
    read_paths = [Path(__file__), R31 / "inputs/fingerprints.npy", R31 / "inputs/descriptors.npy"]
    result = {}
    for role in ("fit", "validation"):
        path = R31 / f"inputs/{role}.npz"
        read_paths.append(path)
        part = dict(np.load(path))
        for stratum, selected in (("all", np.ones(len(part["query"]), bool)), ("hard", part["hard"])):
            rows = np.flatnonzero(selected)
            if not len(rows):
                continue
            equal_fp, equal_desc, pools, different_bits = [], [], [], []
            for i in rows:
                cand = part["candidates"][i]
                cand = cand[cand >= 0]
                truth = int(part["molecule"][i])
                assert truth == cand[int(part["gold"][i])]
                ef = np.all(fp[cand] == fp[truth], axis=1)
                ed = np.all(np.abs(desc[cand] - desc[truth]) <= 1e-6, axis=1)
                assert ef[int(part["gold"][i])] and ed[int(part["gold"][i])]
                equal_fp.append(int(ef.sum()))
                equal_desc.append(int(ed.sum()))
                pools.append(len(cand))
                rivals = cand[cand != truth]
                bits = np.unpackbits(np.bitwise_xor(fp[rivals], fp[truth]), axis=1).sum(axis=1)
                different_bits.extend(int(n) for n in bits)
            def summarize(ties):
                a = np.asarray(ties)
                return dict(
                    queries_with_an_indistinguishable_rival=int((a > 1).sum()),
                    expected_top1_if_representation_known_exactly=float(np.mean(1 / a)),
                    limit="Conditional closed-list information diagnostic, NOT learned-model accuracy",
                )
            result[f"{role}_{stratum}"] = dict(
                queries=len(rows),
                candidate_counts=dict(collections.Counter(map(str, pools))),
                fingerprint1024=summarize(equal_fp),
                descriptors24=summarize(equal_desc),
                different_fingerprint_bits_per_rival_quantiles=np.quantile(different_bits, [0, .25, .5, .75, 1]).tolist(),
            )
    histories = {}
    for path in sorted((R31 / "results").glob("history_graph*.json")):
        read_paths.append(path)
        h = json.loads(path.read_text(encoding="utf-8"))
        histories[path.stem] = dict(completed_epochs=len(h), gradient_steps=192 * len(h),
                                    presentations=192 * 16 * len(h),
                                    effective_mean_passes_over_9974=192 * 16 * len(h) / 9974)
    output = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), seconds=time.monotonic() - started,
        purpose="Audit representation capacity and training exposure; no new predictions, training or evaluation128 access",
        fingerprint_is_hashed=True, descriptor_tolerance=1e-6,
        limitations=[
            "Perfect representation is an oracle available from training structures, not from unknown test spectra.",
            "Distinct fingerprint bits need not be inferable from the measured spectrum.",
            "Fingerprint bit collisions and graph symmetry can remain even at larger dimensions.",
            "Descriptor uniqueness includes properties such as computed logP, not necessarily easy to infer.",
            "No result from this diagnostic establishes generalization or leaderboard gain.",
            "Sampling is nonuniform; mean passes are presentations divided by population, not full-dataset epochs.",
        ],
        panels=result, histories=histories,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in read_paths},
        evaluation128_read=False, reserved_R27_R21_R22_read=False,
    )
    dest.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "hashes"}, indent=2))


if __name__ == "__main__":
    main()
