"""Submit only private version 1 after Kaggle completes the packaged smoke test."""
import csv
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "baseline/team_control_0531"))
from queue_control import cli

SLUG = "jarturo/casmi26-0531-mist-isdb-two-vote"
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
MSG = "Exp11-v1: 0.531 control plus rank-1 promotion on unique MIST MSG-aug and ISDB v5 agreement; prescored on independent natural-product panels."
SOURCE_SHA = "e883da0bb807fc699394e4ec0a46a10630464d601afff5594578f409407252ed"
END = datetime(2026, 12, 14, 23, 59, tzinfo=timezone.utc)


def save(name, record):
    path = HERE / name
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(record, indent=2), encoding="utf-8")
    stage.replace(path)


def query(*args):
    code, output = cli(*args)
    if code:
        raise ConnectionError(output[:350])
    return output


def main():
    nb = HERE / "kernel/casmi26-0531-mist-isdb-two-vote.ipynb"
    push = json.loads((HERE / "push_v1.json").read_bytes())
    if not (hashlib.sha256(nb.read_bytes()).hexdigest() == push["sha256"] == SOURCE_SHA
            and push["version"] == 1 and push["kernel"] == SLUG):
        raise ValueError("Unexpected source or Kaggle version")
    lock = HERE / "submission_attempt_v1.json"
    last = None
    while datetime.now(timezone.utc) < END:
        try:
            history = query("competitions", "submissions", COMP, "--csv", "--page-size", "50")
            rows = list(csv.DictReader(StringIO(history.replace("\r\r\n", "\n"))))
            if not rows or not {"ref", "description", "status", "publicScore"} <= rows[0].keys():
                raise ValueError("Unexpected Kaggle history")
            matches = [row for row in rows if row["description"] == MSG]
            if len(matches) > 1:
                raise RuntimeError("Multiple official receipts for the identical experiment")
            if matches:
                row = matches[0]
                state = (row["ref"], row["status"], row["publicScore"])
                if state != last:
                    save("official_result_v1.json", row)
                    print(*state, flush=True)
                    last = state
                if row["status"].split(".")[-1] in {"COMPLETE", "ERROR", "CANCELLED", "CANCELED"}:
                    return
            elif lock.exists():
                if time.time() - lock.stat().st_mtime > 300:
                    raise RuntimeError("Official attempt has no receipt. Check response before resubmitting.")
            else:
                state = query("kernels", "status", SLUG + "/1").strip()
                if state != last:
                    print(state, flush=True)
                    last = state
                if any("KernelWorkerStatus." + s in state for s in ("ERROR", "CANCELLED", "CANCELED")):
                    raise RuntimeError(state)
                if "KernelWorkerStatus.COMPLETE" in state:
                    out = HERE / "remote_v1"
                    out.mkdir(exist_ok=True)
                    query("kernels", "output", SLUG + "/1", "-p", str(out), "--file-pattern",
                          r"^(exp17_consensus_receipt\.json|submission\.csv)$", "--page-size", "200")
                    receipt = json.loads((out / "exp17_consensus_receipt.json").read_bytes())
                    build = json.loads((HERE / "build_receipt.json").read_bytes())
                    if (receipt["status"] != "commit_smoke" or receipt["queries"] < 1 or receipt["encoded_queries"] < 1
                            or receipt["checkpoint_sha256"] != build["mist_sha256"]["mist_msg_aug.ckpt"]
                            or receipt["isdb_sha256"] != build["isdb_sha256"]
                            or receipt["official_base_sha256"] != hashlib.sha256((out / "submission.csv").read_bytes()).hexdigest()):
                        raise ValueError("Kaggle smoke does not verify the public weights, inputs and output")
                    with lock.open("x", encoding="utf-8") as handle:
                        json.dump(dict(message=MSG, version=1, notebook=SLUG,
                                       utc=datetime.now(timezone.utc).isoformat()), handle)
                    code, answer = cli("competitions", "submit", COMP, "-k", SLUG, "-v", "1", "-f", "submission.csv", "-m", MSG)
                    save("submission_response_v1.json", {"code": code, "response": answer})
                    print(answer, flush=True)
                    if code:
                        raise RuntimeError("Check Kaggle response and history before another attempt")
                    continue
        except (ConnectionError, TimeoutError) as exc:
            print(str(exc), flush=True)
        time.sleep(45)


if __name__ == "__main__":
    main()
