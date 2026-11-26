"""26-nov FIX3 variants: wait for the five scores and, at each one, download the public leaderboard to read our rank inside the
0.509 tie block (tie-break reading, experiments/fix3_variants_20261126/PROTOCOL.txt). Read-only on Kaggle; downloads only the
leaderboard CSV (Arturo's go-ahead, 26-nov). Polls every 3 minutes, stops when the five are scored or after 12 h.

    .venv/Scripts/python.exe -I -X utf8 submissions/hr_exactmass_0495/watch_scores_20261126.py
"""
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KG = ROOT / '.venv' / 'Scripts' / 'kaggle.exe'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
TEAM = 16911128
REFS = {'58960402': 'R repro', '58960421': 'K keep1f', '58962045': 'G gen08', '58962144': 'A a1vt', '58963446': 'N nogen'}
LBDIR = ROOT / 'research' / 'external' / 'lb_20261127'
LOG = ROOT / 'submissions' / 'hr_exactmass_0495' / 'watch_scores_20261126.log'
OUTJ = ROOT / 'experiments' / 'fix3_variants_20261126' / 'scores_and_ranks.json'


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def say(msg):
    line = f'{now()} {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run(*args):
    p = subprocess.run([str(KG), *args], capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env={**__import__('os').environ, 'PYTHONUTF8': '1'})
    return p.returncode, p.stdout + p.stderr


def statuses():
    code, out = run('competitions', 'submissions', '-c', COMP)
    res = {}
    for line in out.splitlines():
        ref = line[:8].strip()
        if ref in REFS:
            st = re.search(r'SubmissionStatus\.([A-Z]+)', line)
            sc = re.search(r'SubmissionStatus\.COMPLETE\s+([0-9.]+)', line)
            res[ref] = (st.group(1) if st else None, sc.group(1) if sc else None)
    return res


def leaderboard(tag):
    LBDIR.mkdir(parents=True, exist_ok=True)
    d = LBDIR / tag
    d.mkdir(exist_ok=True)
    run('competitions', 'leaderboard', '-c', COMP, '--download', '-p', str(d))
    zs = sorted(d.glob('*.zip'))
    if not zs:
        return None
    z = zipfile.ZipFile(zs[-1])
    df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
    me = df[df.TeamId == TEAM].iloc[0]
    blk = df[df.Score == me.Score].sort_values('Rank')
    above = blk[blk.Rank < me.Rank]
    return dict(csv=z.namelist()[0], teams=int(len(df)), rank=int(me.Rank), score=float(me.Score),
                block_first=int(blk.Rank.min()), block_last=int(blk.Rank.max()), block_n=int(len(blk)),
                block_above_us=int(len(above)), above_names=above.TeamName.tolist()[-15:],
                silver_rank=int(0.05 * len(df)), score_at_silver=float(df[df.Rank == int(0.05 * len(df))].Score.iloc[0]))


def main():
    done, record = {}, json.loads(OUTJ.read_text()) if OUTJ.is_file() else {'events': []}
    say('watch start: ' + ', '.join(f'{k}={v}' for k, v in REFS.items()))
    t0 = time.time()
    while len(done) < len(REFS) and time.time() - t0 < 12 * 3600:
        try:
            st = statuses()
        except Exception as e:
            say(f'status error {e!r}')
            time.sleep(180)
            continue
        new = [r for r, (s, _) in st.items() if s in ('COMPLETE', 'ERROR') and r not in done]
        if new:
            for r in new:
                done[r] = st[r]
            lb = None
            try:
                lb = leaderboard(now().replace(':', ''))
            except Exception as e:
                say(f'leaderboard error {e!r}')
            ev = dict(utc=now(), scored=[dict(ref=r, variant=REFS[r], status=st[r][0], public=st[r][1]) for r in new], leaderboard=lb)
            record['events'].append(ev)
            OUTJ.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
            say('scored ' + '; '.join(f'{REFS[r]} ({r}) {st[r][0]} {st[r][1]}' for r in new)
                + (f" | us: rank {lb['rank']} score {lb['score']} | 0.509 block {lb['block_first']}-{lb['block_last']}, above us {lb['block_above_us']}" if lb else ''))
            with open(ROOT / 'experiments' / 'STATUS.txt', 'a', encoding='utf-8', newline='\n') as f:
                f.write(f"\n{now()} Claude (vigilante de puntajes, automatico): " + '; '.join(f'{REFS[r]} ({r}) = {st[r][1]} [{st[r][0]}]' for r in new)
                        + (f"; tabla: puesto {lb['rank']} de {lb['teams']} con {lb['score']}, bloque {lb['block_first']}-{lb['block_last']}, {lb['block_above_us']} equipos del bloque por encima" if lb else '')
                        + '. Detalle en experiments/fix3_variants_20261126/scores_and_ranks.json.\n')
        if len(done) < len(REFS):
            time.sleep(180)
    say(f'watch end: {len(done)} of {len(REFS)} scored')


if __name__ == '__main__':
    main()
