"""Run and checkpoint the original public ICEBERG three-energy prediction code."""

import json
import subprocess
import sys
import time

from prepare import PACKAGE, ROOT, RUN, RUNTIME, digest, load_json, write_json


def run():
    receipt_path = RUN / "inference_freeze.json"
    freeze = load_json(receipt_path)
    if any(digest(ROOT / path) != value for path, value in freeze["files"].items()):
        raise ValueError("Frozen inference source or checkpoints changed")
    results = {}
    output_dir = RUN / "profiles"
    output_dir.mkdir(exist_ok=True)
    for filename, info in freeze["batches"].items():
        source = RUN / "batches" / filename
        if digest(source) != info["sha256"]:
            raise ValueError(f"Frozen batch changed for {filename}")
        destination = output_dir / filename
        stamp = destination.with_suffix(".receipt.json")
        if stamp.exists():
            saved = load_json(stamp)
            if saved["input_sha256"] != info["sha256"] or saved["profiles_sha256"] != digest(destination):
                raise ValueError(f"Invalid checkpoint for {filename}")
            results[filename] = saved
            continue
        temporary = destination.with_suffix(".partial.json")
        log = destination.with_suffix(".log")
        start = time.monotonic()
        print(f"Starting ICEBERG batch {filename}, {info['structures']} structures", flush=True)
        with log.open("wb") as handle:
            subprocess.run([sys.executable, "-B", str(RUNTIME / "simulate.py"), str(PACKAGE), str(source),
                            str(temporary), str(PACKAGE / "site"), "cuda:0", "7200"],
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
        profiles = load_json(temporary)
        if set(profiles) != set(load_json(source)):
            raise ValueError(f"Profile coverage audit does not match batch {filename}")
        destination.parent.mkdir(exist_ok=True)
        temporary.replace(destination)
        result = dict(input_sha256=info["sha256"], profiles_sha256=digest(destination),
                      structures=len(profiles), complete_triplets=sum(v is not None for v in profiles.values()),
                      elapsed_seconds=round(time.monotonic() - start, 2), log_sha256=digest(log))
        write_json(stamp, result)
        results[filename] = result
        print(f"Verified batch {filename}: {json.dumps(result)}", flush=True)
    write_json(RUN / "simulation_receipt.json", dict(inference_sha256=digest(receipt_path), batches=results))


if __name__ == "__main__":
    run()
