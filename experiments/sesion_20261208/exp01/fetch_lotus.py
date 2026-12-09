"""Resume the two published, version-pinned LOTUS files, then check Zenodo MD5."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import time

import requests

BASE = "https://zenodo.org/records/14887271/files/"
FILES = {"pos": "c025e3365ca913b46ec4f6637d381911", "neg": "030bafb2b7b17b4ce49aa4d6ed9d2ef3"}
DATA = Path(__file__).resolve().parent / "data"


def fetch(item):
    mode, checksum = item
    path = DATA / f"isdb_lotus_{mode}_energySum.mgf"
    expected = None
    for attempt in range(16):
        start = path.stat().st_size if path.exists() else 0
        if start and (attempt == 0 or start == expected):
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "md5").hexdigest() == checksum:
                    print(mode, "verified", start, flush=True)
                    return
        try:
            with requests.get(BASE + path.name, headers={"Range": f"bytes={start}-", "Accept-Encoding": "identity"},
                              stream=True, timeout=(30, 75)) as resp:
                resp.raise_for_status()
                if resp.status_code == 206:
                    interval, size = resp.headers["Content-Range"].split("/")
                    if int(interval.split()[1].split("-")[0]) != start:
                        raise ValueError(f"unexpected range {interval}")
                    expected = int(size)
                else:
                    start = 0
                    expected = int(resp.headers.get("Content-Length", "0")) or None
                with path.open("ab" if start else "wb") as handle:
                    for chunk in resp.iter_content(512 * 1024):
                        handle.write(chunk)
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "md5").hexdigest()
            if digest == checksum:
                print(mode, "verified", path.stat().st_size, flush=True)
                return
            raise ValueError(f"MD5 {digest} after {path.stat().st_size} bytes")
        except (OSError, ValueError, requests.RequestException) as exc:
            print(mode, "attempt", attempt+1, str(exc)[:220], flush=True)
            time.sleep(min(3 * (attempt+1), 30))
    raise RuntimeError(f"unverified file {path}")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, FILES.items()))
