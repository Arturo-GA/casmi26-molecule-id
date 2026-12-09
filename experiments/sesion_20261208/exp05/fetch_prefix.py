"""Fetch a bounded prefix of the published processed PF1600 tarball."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from time import perf_counter, sleep
from urllib.request import Request, urlopen


URL = "https://zenodo.org/api/records/10827917/files/pf1600_raw.tar.gz/content"


def fetch(out, size, workers, chunk_size, reuse_prefix=None, url=URL):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(exist_ok=True)
    starts = list(range(0, size, chunk_size))
    if reuse_prefix is not None:
        with reuse_prefix.open("rb") as previous:
            for start in starts:
                end = min(start + chunk_size, size) - 1
                if end >= reuse_prefix.stat().st_size:
                    break
                cached = parts / f"{start}-{end}.part"
                if not cached.exists():
                    previous.seek(start)
                    with cached.open("xb") as handle:
                        handle.write(previous.read(end - start + 1))
    remaining = size - sum(path.stat().st_size for path in parts.glob("*.part"))
    started = perf_counter()

    def segment(start):
        end = min(start + chunk_size, size) - 1
        expected = end - start + 1
        file = parts / f"{start}-{end}.part"
        known = file.stat().st_size if file.exists() else 0
        if known > expected:
            raise ValueError(f"Wrong cached range size: {file}")
        if known == expected:
            return file
        for attempt in range(3):
            first_byte = start + (file.stat().st_size if file.exists() else 0)
            headers = {"Range": f"bytes={first_byte}-{end}", "Accept-Encoding": "identity",
                       "User-Agent": "PF1600-reproducible-coverage-pilot/1.0"}
            try:
                with urlopen(Request(url, headers=headers), timeout=35) as src, file.open("ab") as dst:
                    if src.status != 206 or not src.headers.get("Content-Range", "").startswith(
                            f"bytes {first_byte}-{end}/"):
                        raise RuntimeError(f"Archive server did not honor Range {first_byte}-{end}")
                    while dst.tell() < expected:
                        data = src.read(min(2 ** 16, expected - dst.tell()))
                        if not data:
                            break
                        dst.write(data)
                if file.stat().st_size != expected:
                    raise RuntimeError(f"Truncated archive range {first_byte}-{end}")
                print(f"Received bytes {start}-{end}", flush=True)
                return file
            except (OSError, RuntimeError):
                if attempt == 2:
                    raise
                sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        segments = list(executor.map(segment, starts))
    seconds = perf_counter() - started
    if remaining > 0:
        print(f"Network: {remaining} bytes in {seconds:.1f}s ({remaining / seconds / 2**20:.2f} MiB/s)",
              flush=True)
    pending = out.with_name(out.name + ".partial")
    with pending.open("wb") as output:
        for file in segments:
            with file.open("rb") as src:
                shutil.copyfileobj(src, output)
    pending.replace(out)
    for file in segments:
        file.unlink()
    parts.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mib", type=int, default=32)
    parser.add_argument("--bytes", type=int)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=4)
    parser.add_argument("--reuse-prefix", type=Path)
    args = parser.parse_args()
    length = args.bytes if args.bytes is not None else args.mib * 1024 * 1024
    fetch(args.out, length, args.workers, args.chunk_mib * 1024 * 1024, args.reuse_prefix, args.url)
