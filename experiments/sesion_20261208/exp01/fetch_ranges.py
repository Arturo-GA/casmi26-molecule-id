"""Alternate transfer for a flaky connection, with a checkpoint per byte range."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import shutil
import time

import requests
from fetch_lotus import DATA, FILES

CHUNK = 8 * 1024 * 1024
URL = "https://zenodo.org/api/records/14887271/files/{}/content"


def piece(job):
    url, start, end, path = job
    if path.exists() and path.stat().st_size == end + 1 - start:
        return
    for attempt in range(4):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding":"identity"},
                             timeout=(15, 40))
            r.raise_for_status()
            if r.status_code != 206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
                raise OSError(f"Unexpected range {r.headers.get('Content-Range')}")
            if len(r.content) != end+1-start:
                raise OSError("incomplete part")
            path.with_suffix(".partial").write_bytes(r.content)
            path.with_suffix(".partial").replace(path)
            return
        except (OSError, requests.RequestException) as exc:
            if attempt == 3:
                raise
            time.sleep(2+attempt)


def main():
    all_jobs = []
    groups = {}
    for mode, digest in FILES.items():
        name = f"isdb_lotus_{mode}_energySum.mgf"
        url = URL.format(name)
        root = DATA / (mode+"_parts")
        root.mkdir(exist_ok=True)
        meta = requests.get(url, headers={"Range":"bytes=0-0"}, timeout=30, stream=True)
        with meta:
            meta.raise_for_status()
            total = int(meta.headers["Content-Range"].split("/")[-1])
        dst = DATA / name
        if dst.exists() and dst.stat().st_size == total:
            with dst.open("rb") as fp:
                if hashlib.file_digest(fp, "md5").hexdigest() == digest:
                    continue
        paths = [root / f"{i:012d}.bin" for i in range(0, total, CHUNK)]
        with dst.open("rb") if dst.exists() else open(__file__,"rb") as fp:
            for i, path in zip(range(0,total,CHUNK),paths):
                end = min(i+CHUNK,total)-1
                if dst.exists() and dst.stat().st_size >= end+1 and not path.exists():
                    fp.seek(i)
                    data = fp.read(end+1-i)
                    if len(data)==end+1-i:
                        path.write_bytes(data)
                if not path.exists():
                    all_jobs.append((url,i,end,path))
        groups[mode] = (dst, paths)
    print("pending chunks",len(all_jobs),flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(piece, job) for job in all_jobs]
        for n, future in enumerate(as_completed(futures),1):
            future.result()
            if n % 15 == 0:
                print("received",n,flush=True)
    for mode,(dst,paths) in groups.items():
        assembled = dst.with_suffix(".assembled")
        with assembled.open("wb") as out:
            for path in paths:
                with path.open("rb") as fp:
                    shutil.copyfileobj(fp,out)
        with assembled.open("rb") as fp:
            if hashlib.file_digest(fp,"md5").hexdigest() != FILES[mode]:
                raise ValueError("digest mismatch in "+mode)
        assembled.replace(dst)
        print(mode,"verified",flush=True)

if __name__ == "__main__":
    main()
