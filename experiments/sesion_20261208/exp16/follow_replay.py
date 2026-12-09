"""Finish the new chemistry and consensus checks after a private replay is verified."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def wait_for(path):
    while True:
        if path.is_file():
            try:
                json.loads(path.read_bytes())
                return
            except ValueError:
                pass
        time.sleep(30)


def run(script, *args):
    subprocess.run([sys.executable, '-B', '-X', 'utf8', script, *args], check=True, cwd=ROOT)


def main(panel):
    folder = ROOT / ('exp07' if panel == 'myco' else 'exp03') / 'results' / f'{panel}_0531'
    wait_for(folder / 'base_summary.json')
    run('exp17/consensus.py', 'score', panel)
    run('exp16/score.py', panel)
    run('exp16/tail.py', panel)
    run('exp12/evaluate.py', panel)
    wait_for(ROOT / 'exp14' / panel / 'scores.json')
    run('exp16/combine.py', panel)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=('myco', 'ciead'))
    main(p.parse_args().panel)
