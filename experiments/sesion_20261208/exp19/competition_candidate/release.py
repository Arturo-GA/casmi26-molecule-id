"""Register the privately verified ICEBERG + ISDB notebook and keep its official receipt."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "baseline/team_control_0531"))
from queue_control import cli

SLUG = "jarturo/casmi26-0531-exp19-fresh-ice-isdb-tail"
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "Exp19 v1. Full-window public ICEBERG and ISDB consensus. Promote the shared leader and add jointly supported missing top-five candidates to the tail."
END = datetime(2026, 12, 14, 23, 59, tzinfo=timezone.utc)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    path = HERE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def command(*args):
    code, out = cli(*args)
    if code:
        raise ConnectionError(out[:550])
    return out


def checked_build(kernel, version):
    suffix = "" if version == 1 else f"_v{version}"
    meta = read(kernel / "kernel-metadata.json")
    doc = read(HERE / f"build_receipt_head_tail{suffix}.json")
    assert (doc["with_tail"] and meta["id"] == SLUG and meta["is_private"] and not meta["enable_internet"]
            and digest(kernel / meta["code_file"]) == doc["notebook_sha256"]
            and digest(kernel / "kernel-metadata.json") == doc["metadata_sha256"])
    parity = read(HERE / "parity/receipt.json")
    for panel, count in (("rypar", 43), ("ciead", 200)):
        stamp = parity[panel]["head_tail"]
        assert stamp["candidate_lists_byte_equal"] and stamp["rows"] == count and not stamp["failed_rows"]
        assert digest(HERE / "parity" / f"{panel}_head_tail.csv") == stamp["output_sha256"]
    return doc


def push(build, kernel, version):
    record = f"push_head_tail_v{version}.json"
    if (HERE / record).exists():
        assert read(HERE / record)["notebook_sha256"] == build["notebook_sha256"]
        return
    while datetime.now(timezone.utc) < END:
        code, out = cli("kernels", "push", "-p", str(kernel), "--accelerator", "NvidiaTeslaT4", "-t", "18000")
        print(out, flush=True)
        if "Maximum batch GPU session count" not in out:
            break
        while datetime.now(timezone.utc) < END:
            time.sleep(50)
            states = [cli("kernels", "status", s)[1] for s in (
                "jarturo/casmi26-exp07-myco-base0531-20261207/1", "jarturo/casmi26-0531-mist-isdb-two-vote/1")]
            if any("KernelWorkerStatus." + state in line for state in ("COMPLETE", "ERROR", "CANCELLED", "CANCELED") for line in states):
                break
    else:
        raise RuntimeError("The competition submission period ended")
    actual = re.search(r"Kernel version (\d+) successfully pushed", out, re.I)
    if code or SLUG not in out or not actual or int(actual[1]) != version:
        raise ValueError("Inspect Kaggle before repeating the push")
    save(record, dict(kernel=SLUG, version=version, notebook_sha256=build["notebook_sha256"],
         utc=datetime.now(timezone.utc).isoformat(), response=out))


def verified_remote(build, version):
    out = HERE / f"remote_head_tail_v{version}"
    out.mkdir(exist_ok=True)
    command("kernels", "output", f"{SLUG}/{version}", "-p", str(out), "--file-pattern", r"^(exp19_receipt\.json|submission\.csv)$", "--page-size", "200")
    receipt = read(out / "exp19_receipt.json")
    assert (receipt["status"] == "commit_smoke" and receipt["with_tail"] and receipt["queries"] > 0
            and receipt["isdb_sha256"] == build["isdb_sha256"] and receipt["parent_metadata_sha256"] == build["parent_metadata_sha256"]
            and receipt["official_base_sha256"] == receipt["official_output_sha256"] == digest(out / "submission.csv")
            and receipt["simulated"] == receipt["selected_smiles"])
    if not receipt["batches"] or receipt["selected_smiles"] <= 0:
        raise ValueError("Visible smoke did not exercise the packaged GPU simulator")
    assert all(b["complete"] == b["structures"] for b in receipt["batches"])


def submit(build, version):
    assert read(HERE / f"push_head_tail_v{version}.json")["notebook_sha256"] == build["notebook_sha256"]
    # All runtime revisions implement one scientific policy and share one submission attempt.
    lock = HERE / "submit_attempt_head_tail_v1.json"
    last = None
    while datetime.now(timezone.utc) < END:
        try:
            history = command("competitions", "submissions", COMP, "--csv", "--page-size", "50")
            rows = list(csv.DictReader(StringIO(history.replace("\r\r\n", "\n"))))
            if not rows or not {"ref", "description", "status", "publicScore"} <= rows[0].keys():
                raise ValueError("Unexpected history format")
            matches = [row for row in rows if row["description"] == MESSAGE]
            if len(matches) > 1:
                raise ValueError("Repeated official record")
            if matches:
                row = matches[0]
                state = row["ref"], row["status"], row["publicScore"]
                if state != last:
                    print(*state, flush=True)
                    save(f"official_head_tail_v{version}.json", row)
                if state[1].split(".")[-1] in {"COMPLETE", "ERROR", "CANCELLED", "CANCELED"}:
                    return
            elif lock.exists():
                if time.time() - lock.stat().st_mtime > 300:
                    raise ValueError("Inspect the previous request and history")
                state = "awaiting receipt"
            else:
                state = command("kernels", "status", f"{SLUG}/{version}")
                if state != last:
                    print(state, flush=True)
                if any("KernelWorkerStatus." + x in state for x in ("ERROR", "CANCELLED", "CANCELED")):
                    raise ValueError(state)
                if "KernelWorkerStatus.COMPLETE" in state:
                    verified_remote(build, version)
                    with lock.open("x", encoding="utf-8") as f:
                        json.dump(dict(message=MESSAGE, utc=datetime.now(timezone.utc).isoformat(), version=version), f)
                    code, text = cli("competitions", "submit", COMP, "-k", SLUG, "-v", str(version), "-f", "submission.csv", "-m", MESSAGE)
                    save(f"submit_response_head_tail_v{version}.json", dict(code=code, response=text))
                    print(text, flush=True)
                    if code:
                        raise ValueError("Inspect official response and history")
                    continue
            last = state
        except (ConnectionError, TimeoutError) as exc:
            print(str(exc), flush=True)
        time.sleep(45)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("push", "submit"))
    p.add_argument("--version", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    kernel = HERE / ("kernel_head_tail" if args.version == 1 else f"kernel_head_tail_v{args.version}")
    build = checked_build(kernel, args.version)
    if args.action == "push":
        push(build, kernel, args.version)
    else:
        submit(build, args.version)
