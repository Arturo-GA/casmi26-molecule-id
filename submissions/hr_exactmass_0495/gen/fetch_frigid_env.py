"""GEN-INSERT: copy the generator's offline environment from the public dataset heliosli/casmi26-frigid-e1 into three
archives for our own private dataset (jarturo/casmi26-gen-insert).

Why: Kaggle refuses competition submissions from notebooks that attach a non-versioned dataset ("Submission not allowed:
Your Notebook uses non-versioned datasets [/datasets/heliosli/casmi26-frigid-e1]"), so the notebook cannot mount that
dataset directly. What is copied is public third-party material, unchanged: the cp313 wheels of FRIGID's Python
dependencies (PyPI packages), the source of github.com/coleygroup/FRIGID (dlm/ and mist/) and the tokenizer files of
the public Hugging Face model datamol-io/safe-gpt. The demo encoder and the checkpoints of that dataset are NOT copied.

    .venv/Scripts/python.exe -I -X utf8 submissions/hr_exactmass_0495/gen/fetch_frigid_env.py
Downloads to datasets/_frigid_env_src/ (not versioned) and writes wheels313.tar, frigid_src.tar and safes.tar into
datasets/casmi26-gen-insert/. Read-only towards Kaggle.
"""
import hashlib
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KAGGLE = ROOT / '.venv' / 'Scripts' / 'kaggle.exe'
SRC = 'heliosli/casmi26-frigid-e1'
DL = ROOT / 'datasets' / '_frigid_env_src'
OUT = ROOT / 'datasets' / 'casmi26-gen-insert'
KEEP = ('wheels313/', 'frigid_src/', 'safes/models--datamol-io--safe-gpt/')


def run(*args):
    p = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, encoding='utf-8', errors='replace')
    return p.returncode, p.stdout + p.stderr


def listing():
    files, tok = [], None
    for _ in range(20):
        a = ['datasets', 'files', SRC, '--page-size', '200', '-v']
        if tok:
            a += ['--page-token', tok]
        code, out = run(*a)
        assert code == 0, out[-300:]
        for l in out.splitlines():
            m = re.match(r'^([^,]+),(\d+),', l)
            if m:
                files.append((m.group(1), int(m.group(2))))
        m = re.search(r'[Nn]ext [Pp]age [Tt]oken *= *(\S+)', out)
        if not m:
            break
        tok = m.group(1)
    return files


def main():
    files = [(f, s) for f, s in listing() if f.startswith(KEEP)]
    print('files to copy', len(files), '| bytes', sum(s for _, s in files))
    DL.mkdir(parents=True, exist_ok=True)
    for i, (f, size) in enumerate(files):
        dst = DL / f
        if dst.is_file() and dst.stat().st_size == size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if size == 0:                             # the cache's snapshot symlinks are stored as empty files: keep them empty (the cell restores them from the blobs)
            dst.write_bytes(b'')
            continue
        for attempt in range(4):
            code, out = run('datasets', 'download', SRC, '-f', f, '-p', str(dst.parent), '--force')
            z = dst.parent / (dst.name + '.zip')
            if z.is_file():                       # large single files arrive zipped
                import zipfile
                with zipfile.ZipFile(z) as zz:
                    zz.extractall(dst.parent)
                z.unlink()
            if dst.is_file() and dst.stat().st_size == size:
                break
            if '429' in out:
                time.sleep(30)
            time.sleep(2)
        assert dst.is_file() and dst.stat().st_size == size, (f, size, dst.stat().st_size if dst.is_file() else None, out[-200:])
        if i % 25 == 0:
            print(i, 'of', len(files), f, flush=True)
    manifest = {}
    for name, prefix in (('wheels313', 'wheels313/'), ('frigid_src', 'frigid_src/'), ('safes', 'safes/')):
        tar = OUT / f'{name}.tar'
        with tarfile.open(tar, 'w') as t:
            for f, _ in sorted(files):
                if f.startswith(prefix):
                    t.add(DL / f, arcname=f)
        manifest[name] = dict(files=sum(f.startswith(prefix) for f, _ in files), bytes=tar.stat().st_size, sha256=hashlib.sha256(tar.read_bytes()).hexdigest())
        print(name, manifest[name])
    (OUT / 'ENV_MANIFEST.json').write_text(json.dumps(dict(source=SRC, note='copied unchanged: public PyPI wheels (cp313), FRIGID source, safe-gpt tokenizer files', archives=manifest), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
