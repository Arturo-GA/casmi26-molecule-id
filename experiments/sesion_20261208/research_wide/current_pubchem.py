"""Archive current PubChem same-connectivity lookups for curated panel standards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import requests


ROOT = Path(__file__).resolve().parents[1]
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
LABELS = {"rypar": ROOT / "exp03/panel/labels.json", "ciead": ROOT / "exp03/panel/ciead/labels.json"}


def query(smiles):
    attempts = []
    for suffix, params in [("fastidentity/smiles/cids/JSON", {"smiles": smiles, "identity_type": "same_connectivity"}),
                           ("smiles/cids/JSON", {"smiles": smiles})]:
        for delay in (0.25, 1.0, 2.0):
            time.sleep(delay)
            try:
                response = requests.get(f"{PUG}/{suffix}", params=params, timeout=20)
            except requests.RequestException as error:
                attempts.append({"route": suffix, "error": type(error).__name__})
                continue
            attempts.append({"route": suffix, "status": response.status_code})
            if response.status_code == 404:
                try:
                    code = response.json().get("Fault", {}).get("Code")
                except requests.exceptions.JSONDecodeError:
                    code = None
                if code == "PUGREST.NotFound" and suffix.startswith("fastidentity"):
                    return {"status": "no_same_connectivity_match", "cids": [], "attempts": attempts}
                break
            if response.ok:
                try:
                    cids = response.json()["IdentifierList"]["CID"]
                except (ValueError, KeyError):
                    continue
                if isinstance(cids, list) and cids:
                    status = "same_connectivity_match" if suffix.startswith("fastidentity") else "exact_only_match"
                    return {"status": status, "cids": cids, "attempts": attempts}
            if response.status_code not in {429, 500, 502, 503, 504}:
                break
    return {"status": "unresolved", "cids": [], "attempts": attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=LABELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(LABELS[args.panel].read_text(encoding="utf-8"))
    checked_at = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = dict(zip((r["molecule_id"] for r in rows), pool.map(query, (r["smiles"] for r in rows))))
    args.output.write_text(json.dumps({"source": PUG, "checked_at": checked_at, "checks": checks}, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
