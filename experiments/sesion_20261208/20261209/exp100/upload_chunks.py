"""Resumable chunked upload of the replay inputs (same layout as upload.py) to one pod: every stream's files are split
into ~800 MB chunks (tar -T file list), each chunk is sent with tar | ssh and recorded in a local state file once the
pod answers CHUNK_OK; failed chunks are retried. Usage: python upload_chunks.py <tag>   (uses runpod/sshcmd_<tag>.txt)"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1]
os.environ['SSHCMD_FILE'] = f'sshcmd_{TAG}.txt'
import upload  # noqa: E402  (stream definitions)

SSH = (HERE / 'runpod' / f'sshcmd_{TAG}.txt').read_text(encoding='ascii').strip()
STATE = HERE / f'pod3/chunks_{TAG}.json'
LISTS = HERE / f'pod3/lists_{TAG}'
LISTS.mkdir(exist_ok=True)
LIMIT = 800 * 2 ** 20


def chunks():
    out = []
    for n, (src, items, dst, tr) in upload.STREAMS.items():
        files = []
        for it in items:
            base = Path(src) / it
            for p in sorted(base.rglob('*')):
                if p.is_file():
                    files.append((p.relative_to(src).as_posix(), p.stat().st_size))
        cur, size = [], 0
        for f, s in files:
            if cur and size + s > LIMIT:
                out.append((n, src, dst, tr, cur)); cur, size = [], 0
            cur.append(f); size += s
        if cur:
            out.append((n, src, dst, tr, cur))
    return out


def main():
    done = set(json.loads(STATE.read_text())) if STATE.exists() else set()
    C = chunks()
    print(TAG, 'chunks', len(C), 'done', len(done), flush=True)
    t0 = time.time()
    for rnd in range(8):
        todo = [i for i in range(len(C)) if str(i) not in done]
        if not todo:
            break
        for i in todo:
            n, src, dst, tr, files = C[i]
            lst = LISTS / f'{i}.txt'
            lst.write_text('\n'.join(files) + '\n', encoding='utf-8')
            remote = f"mkdir -p {dst} && tar -xf - -C {dst} {tr} && echo CHUNK_OK"
            cmd = f'tar -cf - -C "{src}" -T "{lst}" | {SSH} "{remote}"'
            try:
                r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=1800)
                ok = 'CHUNK_OK' in r.stdout
            except subprocess.TimeoutExpired:
                ok = False
            if ok:
                done.add(str(i)); STATE.write_text(json.dumps(sorted(done)))
            print(f'{TAG} round {rnd} chunk {i}/{len(C)} stream {n} ok={ok} {time.time() - t0:.0f}s', flush=True)
        time.sleep(10)
    left = [i for i in range(len(C)) if str(i) not in done]
    print(TAG, 'ALL_OK' if not left else f'MISSING {left}', flush=True)


if __name__ == '__main__':
    main()
