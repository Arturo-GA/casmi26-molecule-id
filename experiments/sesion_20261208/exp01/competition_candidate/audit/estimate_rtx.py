"""Extrapolate measured per-band RTX throughput to fixed workload scenarios."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BANK = ROOT.parents[1] / "data" / "ice"


def main():
    run = json.loads((ROOT / "rtx_benchmark.json").read_bytes())
    manifest = json.loads((BANK / "BUILD.json").read_bytes())
    bands = run["bands"]
    assert len(bands) == len(manifest["cobertura_por_masa"])
    assert all(row["finished"] for row in bands)
    rates = [row["seconds"] / row["structures"] for row in bands]
    volumes = list(manifest["cobertura_por_masa"].values())
    pool = [pair[1] for pair in volumes]
    covered = [pair[0] for pair in volumes]
    full_seconds = sum(n * t for n, t in zip(pool, rates, strict=True))
    covered_seconds = sum(n * t for n, t in zip(covered, rates, strict=True))
    lower_mass_seconds = sum(n * t for n, t in zip(pool[:3], rates[:3], strict=True))
    scenarios = {"catalogue_mix": full_seconds / sum(pool), "below_700_mix": lower_mass_seconds / sum(pool[:3]),
                 "only_1200_or_more": rates[-1]}
    estimates = dict(full_catalogue_structure_count=sum(pool), full_catalogue_hours=full_seconds / 3600,
                     already_covered_structure_count=sum(covered), already_covered_hours=covered_seconds / 3600,
                     runtime_minutes={mix: {str(n): n * dt / 60 for n in (1000, 3000)}
                                      for mix, dt in scenarios.items()},
                     benchmark_elapsed_seconds=sum(row["seconds"] for row in bands),
                     structures=sum(row["structures"] for row in bands), accepted=sum(row["accepted"] for row in bands),
                     complete=sum(row["completed_structures"] for row in bands),
                     attempted_profiles=sum(row["attempted"] for row in bands),
                     returned_profiles=sum(row["returned_profiles"] for row in bands))
    report = json.dumps(estimates, indent=2) + "\n"
    (ROOT / "rtx_estimates.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
