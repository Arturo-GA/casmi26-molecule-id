"""Inventory research artifacts without running experiments or contacting services.

Run with a working Python interpreter from the repository root. This writes only
docs/archive_manifest.json. Raw competition data and environments are excluded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/archive_manifest.json'
SCOPES = ('experiments', 'submissions', 'research', 'datasets', 'tools', 'docs')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files = []
    for scope in SCOPES:
        for path in sorted((ROOT / scope).rglob('*')):
            if not path.is_file() or path == OUT:
                continue
            if '__pycache__' in path.parts or '.numba_cache' in path.parts:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if path.suffix in {'.pyc', '.nbc', '.nbi'}:
                continue
            files.append((path, rel))
    # NUL-delimited bytes avoid Windows text-mode CRLF translation in stdin.
    ignored = subprocess.run(
        ['git', 'check-ignore', '--stdin', '-z'],
        input=b''.join(rel.encode('utf-8') + b'\0' for _, rel in files),
        capture_output=True, cwd=ROOT, check=False,
    )
    if ignored.returncode not in (0, 1):
        raise RuntimeError(ignored.stderr.decode('utf-8', errors='replace'))
    ignored_paths = set(ignored.stdout.decode('utf-8').strip('\0').split('\0'))
    records = []
    for path, rel in files:
        records.append(dict(path=rel, bytes=path.stat().st_size,
                            sha256=digest(path),
                            stored_in_git=rel not in ignored_paths))
    obj = dict(
        scope='E1-E11 research archive; raw competition data and environments excluded',
        notes=[
            'No model inference, training, or submissions are executed by this tool.',
            'stored_in_git reflects gitignore policy, verified separately after staging.',
            'Ignored binaries remain local; obtain external data through Kaggle metadata.',
            'This manifest intentionally excludes itself; timestamps of individual runs remain in their logs.',
        ],
        files=records,
    )
    OUT.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(files=len(records), included=sum(r['stored_in_git'] for r in records),
                         omitted=sum(not r['stored_in_git'] for r in records))))


if __name__ == '__main__':
    main()
