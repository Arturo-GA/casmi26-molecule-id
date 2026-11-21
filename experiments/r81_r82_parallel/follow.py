"""One-shot Kaggle follow-up. Start the single pending run, fetch pinned weights and score R80."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest

from curate import CACHE, HERE, R80, R80_CACHE, sha

ACTIVE = {"NEW_SCRIPT", "QUEUED", "PENDING", "INITIALIZING", "RUNNING"}
RENEWAL = datetime.fromisoformat("2026-11-14T00:00:00+00:00")


def record(arm, phase, **details):
    dst = HERE / (arm + "_state.json")
    data = dict(arm=arm, phase=phase, **details)
    if dst.exists():
        old = json.loads(dst.read_bytes())
        if old.get("monitor_pid") == os.getpid() and data == {k: v for k, v in old.items() if k not in ("time_utc", "monitor_pid")}:
            return
    data.update(time_utc=datetime.now(timezone.utc).isoformat(), monitor_pid=os.getpid())
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    print(data["time_utc"], arm, phase, flush=True)


def status(api, ref, missing_ok=False):
    try:
        value = api.kernels_status(ref)
        return value.status.name, str(value.failure_message or "")[:1400]
    except requests.HTTPError as exc:
        if missing_ok and exc.response.status_code == 404:
            return "MISSING", ""
        raise
    except ValueError as exc:
        if missing_ok and "kernels.get" in str(exc):
            return "MISSING", ""
        raise


def download(api, ref, version, filename, dest):
    req = ApiDownloadKernelOutputRequest()
    req.owner_slug, req.kernel_slug = ref.split("/")
    req.version_number, req.file_path = version, filename
    with api.build_kaggle_client() as client:
        data = client.kernels.kernels_api_client.download_kernel_output(req)
    response = data if isinstance(data, requests.Response) else requests.get(data.url, stream=True, timeout=120)
    tmp = dest.with_suffix(".part")
    with response, tmp.open("wb") as handle:
        response.raise_for_status()
        for piece in response.iter_content(1 << 18):
            handle.write(piece)
    os.replace(tmp, dest)


def collect(api, arm, meta, version):
    dest = CACHE / (arm + "_v" + str(version))
    dest.mkdir(exist_ok=True)
    note = dest / (arm + "_receipt.json")
    if not note.exists():
        download(api, meta["ref"], version, note.name, note)
    receipt = json.loads(note.read_bytes())
    assert receipt["arm"] == arm and all(receipt[a] == meta[b] for a, b in
                    [("protocol", "protocol"), ("roster", "plan"), ("source", "train"), ("features", "features"), ("trainer", "trainer")])
    model = dest / (arm + "_model.npz")
    if not model.exists() or sha(model) != receipt["model_sha"]:
        download(api, meta["ref"], version, model.name, model)
    assert sha(model) == receipt["model_sha"]
    (HERE / note.name).write_bytes(note.read_bytes())
    return dest


def submit_r82(api, meta):
    if datetime.now(timezone.utc) >= RENEWAL:
        return "WINDOW_ENDED"
    folder = CACHE / "r82"
    assert sha(folder / "kernel.py") == meta["kernel"]
    k = json.loads((folder / "kernel-metadata.json").read_bytes())
    assert k["id"] == meta["ref"] and k["is_private"] and not k["enable_internet"] and k["enable_gpu"]
    response = api.kernels_push(str(folder), timeout="7200", acc="NvidiaTeslaT4")
    if response.error and "Maximum batch GPU session count" in response.error:
        return "WAITING_FOR_GPU_SLOT"
    if response.error:
        raise RuntimeError(response.error)
    assert response.versionNumber == 1
    (CACHE / "r82_launch.json").write_text(json.dumps(dict(version=1, ref=meta["ref"], utc=datetime.now(timezone.utc).isoformat())))
    return "QUEUED"


def main():
    api = KaggleApi()
    api.authenticate()
    builds = json.loads((HERE / "build.json").read_bytes())
    base = R80_CACHE / "remote_v1/r80_blind_rankings.csv"
    model_folders = {}
    finished = set()
    while len(finished) < 2:
        try:
            phases = {a: status(api, m["ref"], a == "r82") for a, m in builds.items() if a not in finished}
            if phases.get("r82", ("",))[0] == "MISSING":
                if (CACHE / "r82_launch.json").exists():
                    phases["r82"] = ("QUEUED", "")
                elif phases.get("r81", ("COMPLETE",))[0] in ACTIVE and status(api, "jarturo/casmi26-r80-v589-polarity-baseline")[0] in ACTIVE:
                    phases["r82"] = ("WAITING_FOR_GPU_SLOT", "")
                else:
                    phases["r82"] = (submit_r82(api, builds["r82"]), "")
            for arm, (phase, error) in phases.items():
                if phase in ACTIVE or phase == "WAITING_FOR_GPU_SLOT":
                    record(arm, phase, ref=builds[arm]["ref"])
                    continue
                if phase != "COMPLETE":
                    record(arm, phase, ref=builds[arm]["ref"], detail=error)
                    finished.add(arm)
                    continue
                if arm not in model_folders:
                    model_folders[arm] = collect(api, arm, builds[arm], 1)
                if not base.exists() or not (base.parent / "r80_lock.json").exists():
                    r80_phase = json.loads((R80 / "state.json").read_bytes())["phase"]
                    if r80_phase in {"ERROR", "CANCELLED", "CANCELED", "FOLLOWUP_ERROR"}:
                        record(arm, "BASELINE_REQUIRES_RECOVERY", ref=builds[arm]["ref"], baseline=r80_phase)
                        finished.add(arm)
                    else:
                        record(arm, "TRAINED_WAITING_FOR_V589", ref=builds[arm]["ref"])
                    continue
                from compare import evaluate_arm
                record(arm, "SCORING", ref=builds[arm]["ref"])
                result = evaluate_arm(arm, base, model_folders[arm])
                record(arm, "EVALUATED", ref=builds[arm]["ref"], reserve_delta=result["reserve"]["genuine"]["delta"])
                finished.add(arm)
        except (requests.RequestException, ConnectionError) as exc:
            print(datetime.now(timezone.utc).isoformat(), "Reintentando lectura de Kaggle", type(exc).__name__, flush=True)
        if len(finished) < 2:
            time.sleep(50)


if __name__ == "__main__":
    main()
