"""Finish R83 once, downloading its own version and using the sealed R82 intervention roster."""
import json
import time

import requests
from kaggle.api.kaggle_api_extended import KaggleApi

from curate import HERE, R80, R80_CACHE
from follow import ACTIVE, collect, record, status


def main():
    api = KaggleApi()
    api.authenticate()
    meta = json.loads((HERE / "r83_build.json").read_bytes())["r83"]
    base = R80_CACHE / "remote_v1/r80_blind_rankings.csv"
    dest = None
    while True:
        try:
            phase, error = status(api, meta["ref"])
            if phase in ACTIVE:
                record("r83", phase, ref=meta["ref"])
            elif phase != "COMPLETE":
                record("r83", phase, ref=meta["ref"], detail=error)
                return
            else:
                if dest is None:
                    dest = collect(api, "r83", meta, 1)
                if (HERE / "r82_results.json").exists():
                    from controls_compare import compare_controls
                    record("r83", "SCORING", ref=meta["ref"])
                    result = compare_controls(base, dest)
                    record("r83", "EVALUATED", ref=meta["ref"], superior=result["differential_superior"])
                    return
                r80 = json.loads((R80 / "state.json").read_bytes())["phase"]
                if r80 in {"ERROR", "CANCELLED", "CANCELED", "FOLLOWUP_ERROR"}:
                    record("r83", "BASELINE_REQUIRES_RECOVERY", ref=meta["ref"], baseline=r80)
                    return
                record("r83", "TRAINED_WAITING_FOR_V589", ref=meta["ref"])
        except requests.RequestException as exc:
            print("Reintentando lectura de R83", type(exc).__name__, flush=True)
        time.sleep(50)


if __name__ == "__main__":
    main()
