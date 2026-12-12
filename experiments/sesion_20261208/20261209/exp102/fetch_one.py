"""Fetch ONLY submission.csv from a finished kernel's output.

`kaggle kernels output` downloads everything, and this pipeline writes well over a gigabyte of
intermediates (analog_logits.npz and friends) at ~9 MB/min - an hour of waiting for an 800 KB file we
need in minutes, with the submission window closing at 23:59 UTC. The API lists the output files with
their individual URLs, so this takes the one file and leaves the rest.

Usage: fetch_one.py <owner/slug> <dest-dir> [filename]
"""
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


def main():
    slug, dest = sys.argv[1], Path(sys.argv[2])
    want = sys.argv[3] if len(sys.argv) > 3 else 'submission.csv'
    owner, name = slug.split('/')
    dest.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()
    # kernels_output takes a file_pattern, so only the wanted file is transferred.
    res = api.kernels_output(slug, str(dest), file_pattern=want, force=True, quiet=False)
    print(f'kernels_output returned {type(res).__name__}')
    hit = [str(p) for p in dest.rglob('*') if p.name == want]
    if not hit:
        local = [p.name for p in dest.rglob('*')]
        print(f'{want} not retrieved; dest holds {local[:10]}')
        return 1
    p = Path(hit[0])
    rows = len(p.read_text(encoding='utf-8', errors='replace').splitlines())
    print(f'{p} | {p.stat().st_size} bytes | {rows} lines')
    return 0


if __name__ == '__main__':
    sys.exit(main())
