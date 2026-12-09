"""Copy the published KP337 graphs with integrity checks and paced requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


RECORDS = (10285076, 10285383, 10285452, 10285516)
ROOT = Path(__file__).resolve().parent


def load_plan(root):
    by_record = []
    for record in RECORDS:
        meta = json.loads((root / f"zenodo_{record}.json").read_text(encoding="utf-8"))
        files = []
        for item in meta["files"]:
            name = item["key"]
            if not re.fullmatch(r"MSV000093464_KP\d+_Positive_merged_graph_[0-9a-f]+\.ttl\.gz", name):
                raise ValueError(f"Unexpected public graph filename {name}")
            files.append(dict(record=record, name=name, size=item["size"], md5=item["checksum"].split(":", 1)[1],
                              url=item["links"]["self"]))
        files.sort(key=lambda row: hashlib.sha256(("20261208/" + row["name"]).encode()).hexdigest())
        by_record.append(files)
    ordering = [files[i] for i in range(max(map(len, by_record))) for files in by_record if i < len(files)]
    if len(ordering) != 337 or len({r["name"].split("_")[1] for r in ordering}) != 337:
        raise ValueError("The source inventory must have 337 unique KP sample IDs")
    return ordering


def valid(path, row):
    return (path.is_file() and path.stat().st_size == row["size"]
            and hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() == row["md5"])


def fetch(plan, out, interval):
    out.mkdir(exist_ok=True, parents=True)
    lock = Lock()
    next_request = monotonic()

    def single(row):
        nonlocal next_request
        path = out / row["name"]
        if valid(path, row):
            return row["name"]
        pending = path.with_suffix(".part")
        for attempt in range(3):
            with lock:
                wait = max(0, next_request - monotonic())
                if wait:
                    sleep(wait)
                next_request = monotonic() + interval
            try:
                offset = pending.stat().st_size if pending.exists() else 0
                hdr = {"User-Agent": "KP337-reproducible-coverage/1.0", "Accept-Encoding": "identity"}
                if offset:
                    hdr["Range"] = f"bytes={offset}-"
                opts = Request(row["url"], headers=hdr)
                with urlopen(opts, timeout=22) as response:
                    if response.status == 200:
                        mode = "wb"
                    elif response.status == 206 and response.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"):
                        mode = "ab"
                    else:
                        raise OSError("unexpected partial response for graph")
                    with pending.open(mode) as destination:
                        while destination.tell() < row["size"]:
                            payload = response.read(min(65536, row["size"] - destination.tell()))
                            if not payload:
                                break
                            destination.write(payload)
                if not valid(pending, row):
                    if pending.stat().st_size >= row["size"]:
                        pending.unlink()
                    raise OSError(f"incomplete or invalid graph: {row['name']}")
                pending.replace(path)
                return row["name"]
            except (OSError, URLError) as error:
                if attempt == 2:
                    print(f"Unavailable graph {row['name']}: {error}", flush=True)
                    return None
                default = 3 ** (attempt + 1)
                retry_after = error.headers.get("Retry-After") if isinstance(error, HTTPError) else None
                retry = int(retry_after) if retry_after and retry_after.isdecimal() else default
                if isinstance(error, HTTPError) and error.code == 429:
                    with lock:
                        next_request = max(next_request, monotonic() + retry)
                else:
                    sleep(retry)

    success = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, name in enumerate(executor.map(single, plan), 1):
            if name:
                success.append(name)
            if i % 32 == 0 or i == len(plan):
                print(f"KP337 graphs: {len(success)}/{i} verified ({len(plan)} requested)", flush=True)
    print(f"Complete: {len(success)}/{len(plan)} graphs verified", flush=True)
    return success


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, default=ROOT / "data")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, default=337)
    p.add_argument("--interval", type=float, default=1.1)
    args = p.parse_args()
    plan = load_plan(args.metadata)[:args.limit]
    (args.metadata / f"download_plan_{len(plan)}.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    fetched = fetch(plan, args.out, args.interval)
    if len(fetched) != len(plan):
        raise SystemExit(2)
