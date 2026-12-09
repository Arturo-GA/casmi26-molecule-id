"""Cache the complete model-tagged MGF for each prospectively fixed formula and sign."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "raw"
COHORT = ROOT / "exp62/cohort.json"
URL = "https://iceberg-ms.mit.edu/download_mgf"


def download(pair, model="glacier", cache=None):
    formula, sign = pair
    stem = formula + "_" + sign
    folder = CACHE if cache is None else cache
    out = folder / (stem + ".mgf")
    receipt = folder / (stem + ".json")
    if receipt.exists() and out.exists():
        record = json.loads(receipt.read_bytes())
        if record["state"] == "complete" and record["bytes"] == out.stat().st_size:
            return record
    adduct = {"pos": "[M+H]+", "neg": "[M-H]-"}[sign]
    params = dict(formula=formula, adduct=adduct)
    if model == "glacier":
        params["model"] = "glacier"
    elif model != "iceberg":
        raise ValueError(model)
    marker = ("DESCRIPTION=" + model.upper() + " prediction").encode()
    tmp = out.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(URL, params=params, stream=True, timeout=(15, 120),
                              headers={"Accept-Encoding": "identity"}) as response:
                pieces = response.iter_content(128 * 1024)
                first = next(pieces, b"")
                if response.status_code == 404 or (b"BEGIN IONS" not in first and
                                                   (b"MGF file not found" in first or response.url.rstrip("/") == URL.rsplit("/", 1)[0])):
                    record = dict(state="unavailable", formula=formula, sign=sign, url=response.url)
                    break
                response.raise_for_status()
                if marker not in first.split(b"END IONS", 1)[0].splitlines():
                    raise ValueError("Wrong model response: " + repr(first[:90]))
                expected = response.headers.get("Content-Length")
                h = sha256()
                with tmp.open("wb") as f:
                    f.write(first)
                    h.update(first)
                    for piece in pieces:
                        f.write(piece)
                        h.update(piece)
                n = tmp.stat().st_size
                if expected and n != int(expected):
                    raise OSError(f"Incomplete: {n}/{expected}")
                tmp.replace(out)
                record = dict(state="complete", formula=formula, sign=sign, url=response.url,
                              bytes=n, sha256=h.hexdigest())
                break
        except (requests.RequestException, OSError, ValueError) as e:
            if attempt == 2:
                record = dict(state="failed", formula=formula, sign=sign, error=str(e))
            else:
                delay = 2**attempt
                if isinstance(e, requests.HTTPError) and e.response is not None and e.response.status_code == 429:
                    header = e.response.headers.get("Retry-After", "")
                    if header.isdigit():
                        delay = max(1, int(header))
                    elif header:
                        try:
                            delay = max(1, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
                        except (TypeError, ValueError):
                            delay = 60 * (attempt + 1)
                    else:
                        delay = 60 * (attempt + 1)
                sleep(delay)
    receipt.write_text(json.dumps(record, indent=2), encoding="utf8")
    print(stem, record["state"], record.get("bytes", ""), flush=True)
    return record


def main():
    CACHE.mkdir(exist_ok=True)
    groups = json.loads(COHORT.read_bytes())
    pairs = sorted({(r["formula"], r["sign"]) for g in groups.values() for r in g.values()})
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(download, pairs))
    (HERE / "download.json").write_text(json.dumps(dict(cohort_sha256=sha256(COHORT.read_bytes()).hexdigest(),
                  protocol_sha256=sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(), records=records),
                  indent=2), encoding="utf8")
    if any(r["state"] == "failed" for r in records):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
