"""Page through a kernel's output listing and fetch ONLY submission.csv.

Two traps found the hard way:
  1. `kaggle kernels output` pulls the whole output - 1.26 GB of intermediates here at ~9 MB/min - and
     the watcher's copy finished without the one file we need;
  2. `kernels_output(..., file_pattern=...)` defaults to page_size=20, so a pattern search only ever
     looked at the FIRST 20 files of an output with 1300+. That is why it came back with
     baseline_submission.csv and nothing else - not evidence that submission.csv is missing.

So this walks every page with the returned token, prints what it finds, and downloads the exact match.

Usage: fetch_sub.py <owner/slug> <dest-dir> [filename]
"""
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


def main():
    slug, dest = sys.argv[1], Path(sys.argv[2])
    want = sys.argv[3] if len(sys.argv) > 3 else 'submission.csv'
    dest.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()

    token, page, seen = None, 0, []
    while True:
        page += 1
        res = api.kernels_output(slug, str(dest), file_pattern=want, force=True, quiet=True,
                                 page_token=token, page_size=100)
        files, token = (res if isinstance(res, tuple) and len(res) == 2 else (res, None))
        names = [Path(str(f)).name for f in (files or [])]
        seen.extend(names)
        print(f'page {page}: {len(names)} matching file(s) {names[:6]} | next token {bool(token)}')
        if any(n == want for n in names) or not token or page > 60:
            break

    hit = [p for p in dest.rglob('*') if p.name == want]
    if not hit:
        print(f'{want} NOT among the matches after {page} page(s); matched names seen: {sorted(set(seen))}')
        return 1
    p = hit[0]
    rows = len(p.read_text(encoding='utf-8', errors='replace').splitlines())
    print(f'OK {p} | {p.stat().st_size} bytes | {rows} lines')
    return 0


if __name__ == '__main__':
    sys.exit(main())
