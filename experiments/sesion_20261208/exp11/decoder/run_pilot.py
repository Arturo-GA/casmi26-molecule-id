"""Run and freeze the two predeclared 128-draw blind FRIGID arms."""

import argparse
import json
import os
import subprocess
import sys
import time

from common import HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes", type=float, default=0)
    parser.add_argument("--checkpoint", choices=("msg-aug",), required=True)
    args = parser.parse_args()
    pilot = HERE.parent / "pilot" / args.checkpoint
    output_dir = HERE / args.checkpoint
    smoke = HERE / "smoke_output.jsonl"
    required = [pilot / "freeze.json", pilot / "real.npz", pilot / "control.npz",
                smoke.with_name(smoke.name + ".receipt.json")]
    deadline = time.monotonic() + args.wait_minutes * 60
    while not all(p.is_file() for p in required):
        if time.monotonic() >= deadline:
            raise FileNotFoundError([str(p) for p in required if not p.is_file()])
        time.sleep(15)
    if not any(json.loads(line)["candidates"] for line in smoke.read_text(encoding="utf-8").splitlines()):
        raise RuntimeError("Pretrained smoke generated no formula-matched candidate")
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str(HERE / ".pycache"), HF_HOME=str(HERE / "hf_cache"))
    subprocess.run([sys.executable, str(HERE / "freeze_pilot.py"), "--checkpoint", args.checkpoint,
                    "--input-only"], env=env, check=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    for arm in ("real", "control"):
        dest = output_dir / f"pilot_{arm}_predictions.jsonl"
        if dest.is_file() and dest.with_name(dest.name + ".receipt.json").is_file():
            continue
        subprocess.run([sys.executable, str(HERE / "decode.py"), str(pilot / f"{arm}.npz"), str(dest),
                        "--samples", "128", "--batch-size", "16", "--seed", "115909"], env=env, check=True)
    subprocess.run([sys.executable, str(HERE / "freeze_pilot.py"), "--checkpoint", args.checkpoint], env=env, check=True)


if __name__ == "__main__":
    main()
