"""One-shot local follow-up for a specific kernel version. Never launches Kaggle jobs."""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest

from evaluate import evaluate
from prepare import CACHE, HERE
from report import write_report

REF = "jarturo/casmi26-r80-v589-polarity-baseline"
ACTIVE = {"NEW_SCRIPT", "QUEUED", "RUNNING", "INITIALIZING", "PENDING"}


def state(version, phase, **extra):
    now = datetime.now(timezone.utc).isoformat()
    value = dict(phase=phase, version=version, ref=REF, utc=now, pid=os.getpid(), **extra)
    path = HERE/"state.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
    os.replace(tmp, path)
    write_report(phase, version)
    print(now, phase, flush=True)


def fetch(api, version, name, dst):
    req = ApiDownloadKernelOutputRequest()
    req.owner_slug, req.kernel_slug = REF.split("/")
    req.version_number = version
    req.file_path = name
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.download_kernel_output(req)
    if not isinstance(response, requests.Response):
        response = requests.get(response.url, stream=True, timeout=120)
    tmp = dst.with_suffix(dst.suffix+".partial")
    with response, tmp.open("wb") as handle:
        response.raise_for_status()
        for chunk in response.iter_content(1 << 17):
            handle.write(chunk)
    os.replace(tmp, dst)


def main(version):
    api = KaggleApi()
    api.authenticate()
    ref = f"{REF}/{version}"
    stage = None
    while True:
        try:
            response = api.kernels_status(ref)
            current = str(response.status).split(".")[-1]
        except requests.RequestException as exc:
            print("Reintentando lectura del estado", type(exc).__name__, flush=True)
            time.sleep(60)
            continue
        if stage != current:
            state(version, current)
            stage = current
        if current not in ACTIVE:
            break
        time.sleep(60)
    if current != "COMPLETE":
        state(version, current, detail=str(getattr(response, "failure_message", "") or "")[:800])
        return
    folder = CACHE/f"remote_v{version}"
    folder.mkdir(exist_ok=True)
    for name in ("r80_lock.json", "r80_blind_rankings.csv", "r80_main_spectral.json",
                 "r80_external_slice.json", "v43_execution_receipt.json"):
        for attempt in range(5):
            try:
                fetch(api, version, name, folder/name)
                break
            except (requests.RequestException, OSError) as exc:
                if attempt == 4:
                    raise
                print("Reintentando descarga", name, type(exc).__name__, flush=True)
                time.sleep(20)
    score_locked(version, folder)


def score_locked(version, folder):
    state(version, "SCORING_LOCKED_BASELINE")
    report = evaluate(folder/"r80_blind_rankings.csv", folder/"r80_lock.json")
    if report["test_signal"]:
        state(version, "HEADROOM_SUFFICIENT", maximum_gain=report["all"]["max_gain"])
        from correction import run_experiment
        results = run_experiment(folder/"r80_blind_rankings.csv")
        state(version, "CORRECTION_EVALUATED", maximum_gain=report["all"]["max_gain"],
              paired_delta=results["all"]["both_minus_v589"])
    else:
        state(version, "CLOSED_BELOW_HEADROOM", maximum_gain=report["all"]["max_gain"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", type=int)
    parser.add_argument("--recovered", action="store_true")
    args = parser.parse_args()
    version = args.version
    try:
        if args.recovered:
            from prepare import sha
            folder = CACHE/f"remote_v{version}"
            lock = json.loads((folder/"r80_lock.json").read_bytes())
            assert version == 1 and lock["recovery"] == sha(HERE/"recovery_v1.json")
            score_locked(version,folder)
        else:
            main(version)
    except Exception as exc:
        state(version, "FOLLOWUP_ERROR", detail=repr(exc))
        raise
