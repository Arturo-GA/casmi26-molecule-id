"""Audit both frozen de novo outputs and measure identity/rescues with the CASMI metric."""
import argparse
from hashlib import sha256
import json
import sys

import pandas as pd

from formula_gate import BASE, HERE, PANELS, ROOT

sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import key, evaluate, summarize


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_proposals(arm, manifest, decoder):
    p = decoder/f'pilot_{arm}_predictions.jsonl'
    receipt = json.loads(p.with_name(p.name+'.receipt.json').read_bytes())
    if receipt['input_sha256']!=manifest['arm_hashes'][arm] or receipt['output_sha256']!=digest(p):
        raise ValueError(f'Changed {arm} predictions or input')
    rows = [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
    wanted = {r['mid']:r['formula'] for r in manifest['query_list']}
    if {r['molecule_id']:r['formula'] for r in rows}!=wanted or len(rows)!=len(wanted):
        raise ValueError('Pilot identities or formulas changed')
    candidates = []
    for r in rows:
        if r['attempted']!=128:
            raise ValueError('Incomplete sampling')
        best = {}
        for c in r['candidates']:
            k = key(c['smiles'])
            if k and (k not in best or c['tanimoto']>best[k]['tanimoto']):
                best[k] = c
        for k,c in best.items():
            candidates.append((r['molecule_id'],arm,k,c['smiles'],c['tanimoto']))
    df = pd.DataFrame(candidates,columns=['molecule_id','arm','key','smiles','score'])
    g = df.groupby('molecule_id').score
    df['rank'] = g.rank(method='min',ascending=False).astype(int)
    df['rank_hi'] = g.rank(method='max',ascending=False).astype(int)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',choices=['msg-noaug','msg-aug'],default='msg-aug')
    model = parser.parse_args().checkpoint
    folder = HERE/'pilot'
    decoder = HERE/'decoder'
    if model != 'msg-noaug':
        folder /= model
        decoder /= model
    freeze = json.loads((folder/'freeze.json').read_bytes())
    preds = pd.concat([load_proposals(arm, freeze, decoder) for arm in ['real','control']],ignore_index=True)
    rows = pd.DataFrame(freeze['query_list']).set_index('mid')
    report = {}
    for panel,source in PANELS.items():
        ids = set(rows[rows.panel.eq(panel)].index)
        labels = pd.read_json(source/'labels.json')
        labels = labels[labels.molecule_id.isin(ids)]
        assert len(labels)==len(ids)
        known = pd.read_csv(ROOT/'exp01/results/novel'/f'{panel}_window_truth.csv').set_index('molecule_id')
        missing = known[known.lotus_rank.isna() & known.ice_rank.isna()].index
        panel_preds = preds[preds.molecule_id.isin(ids)]
        matched = panel_preds.merge(labels[['molecule_id','truth_metric_key']],on='molecule_id',validate='many_to_one')
        matched = matched[matched.key.eq(matched.truth_metric_key)]
        matched.to_csv(folder/f'{panel}_exact.csv',index=False)
        result = {}
        for arm in ['real','control']:
            guesses = panel_preds[panel_preds.arm.eq(arm)]
            hit = matched[matched.arm.eq(arm)]
            result[arm] = dict(queries=len(ids), with_candidates=guesses.molecule_id.nunique(),unique_candidates=len(guesses),
                exact_any=len(hit), exact_top1=int(hit.rank_hi.le(1).sum()),exact_top3=int(hit.rank_hi.le(3).sum()),
                exact_top25=int(hit.rank_hi.le(25).sum()),exact_outside_scored_windows=sorted(set(hit.molecule_id)&set(missing)))
        csv = BASE[panel]/'replay_ranked.csv'
        audit = BASE[panel]/'replay_audit.json'
        if csv.is_file() and audit.is_file():
            receipt = json.loads(audit.read_bytes())
            if receipt['final_sha']!=digest(csv) or receipt['query_sha']!=digest(source/'blind/casmi_blind_panel.parquet'):
                raise ValueError('Unexpected baseline')
            base = pd.read_csv(csv,dtype=str,keep_default_na=False)
            paired = evaluate(labels,base[base.molecule_id.isin(ids)],panel_preds,['real','control'])
            paired.to_csv(folder/f'{panel}_paired.csv',index=False)
            result['vs_0531'] = {arm:{rule:summarize(d) for rule,d in g.groupby('rule')} for arm,g in paired.groupby('arm')}
        report[panel] = result
    (folder/'scores.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
