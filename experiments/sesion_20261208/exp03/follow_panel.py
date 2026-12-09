"""Score the parallel plant and spectral experiments once a verified private replay arrives."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PANELS = {'ciead':('exp03/panel/ciead','exp03/base531/ciead/results'),
          'myco':('exp07/myco_panel','exp07/base531/results')}


def run(*args):
    subprocess.run([sys.executable,'-B','-X','utf8',*map(str,args)],cwd=ROOT,check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=PANELS)
    name = p.parse_args().panel
    panel, replay = (ROOT / part for part in PANELS[name])
    base, audit = replay/'replay_ranked.csv', replay/'replay_audit.json'
    blind, labels = panel/'blind/casmi_blind_panel.parquet', panel/'labels.json'
    query_sha = sha256(blind.read_bytes()).hexdigest()
    while True:
        if base.is_file() and audit.is_file():
            try:
                stamp = json.loads(audit.read_bytes())
                if stamp['final_sha'] == sha256(base.read_bytes()).hexdigest() and stamp['query_sha'] == query_sha:
                    break
            except (ValueError, KeyError):
                pass
        time.sleep(30)
    metric = 'exp01/competition_candidate/runtime'
    lotus = 'exp05/data/lotus_structures.parquet'
    frozen = ROOT/'exp05'/('full' if name == 'ciead' else 'competition_candidate_verification')
    out = ROOT/'exp05/against_531'/name
    runs = [
        ('exp09/score_promotions.py',name),
        ('exp11/verify_retrieval.py','score','--panel',name),
        ('exp08/score_base.py',name),
        ('exp05/rank.py','--panel',name,'--queries',blind,'--diagnostics',frozen/'coverage.jsonl',
         '--occurrences',lotus,'--lotus-structures',lotus,'--baseline',base,'--metric-tools',metric,'--out',out/'predictions'),
        ('exp05/evaluate.py','--labels',labels,'--metric-tools',metric,'--out',out/'evaluation.json','ranked',
         '--baseline',base,'--predictions',out/'predictions','--anchors',frozen/'candidate_windows.jsonl'),
    ]
    if name == 'ciead':
        runs.append(('exp10/evaluate_frozen.py','--panel',name,'--blind',blind,'--labels',labels,'--metric-tools',metric,
                     '--lotus',lotus,'--frozen','exp10/full','--baseline',base,'--out','exp10/evaluation/ciead'))
    for args in runs:
        run(*args)
    if (ROOT/'exp11/decoder/msg-aug/pilot_control_predictions.jsonl.receipt.json').is_file():
        run('exp11/score_pilot.py','--checkpoint','msg-aug')
    print(f'{name}: completed paired overlays',flush=True)


if __name__ == '__main__':
    main()
