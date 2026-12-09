"""Measure the one-extract rule against an audited, frozen CASMI ranking."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import evaluate, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=('rypar','ciead','myco'))
    args = p.parse_args()
    panel = args.panel
    loc = {'rypar':('exp03/panel','exp03/base531/results'),
           'ciead':('exp03/panel/ciead','exp03/base531/ciead/results'),
           'myco':('exp07/myco_panel','exp07/base531/results')}
    inputs, basepath = (ROOT/v for v in loc[panel])
    out = HERE/'results'/panel
    pred_path = out/'predictions.parquet'
    frozen = json.loads((out/'freeze.json').read_bytes())
    audit = json.loads((basepath/'replay_audit.json').read_bytes())
    csv = basepath/'replay_ranked.csv'
    if not (frozen['predictions_sha256']==hashlib.sha256(pred_path.read_bytes()).hexdigest()
            and frozen['panel_sha256']==audit['query_sha'] and audit['final_sha']==hashlib.sha256(csv.read_bytes()).hexdigest()):
        raise ValueError('Input signatures disagree')
    pred = pd.read_parquet(pred_path)
    base = pd.read_csv(csv,keep_default_na=False,dtype=str)
    labels = pd.read_json(inputs/'labels.json')
    output = {}
    for label, subset in [('all',pred),('without_two_extracts',pred[~pred.already_two_extracts.astype(bool)])]:
        ranks = evaluate(labels,base,subset,['anchored','anchored_shuffled'])
        ranks.to_csv(out/f'paired_{label}.csv',index=False)
        output[label] = {arm:{policy:summarize(rows) for policy,rows in arm_rows.groupby('rule')}
                         for arm,arm_rows in ranks.groupby('arm')}
    (out/'scores_vs_0531.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output['all']['anchored']),flush=True)


if __name__=='__main__':
    main()
