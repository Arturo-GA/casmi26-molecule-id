"""Intersect a measured plant ion with a documented occurrence and two simulated spectra."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'exp05'))
from occurrences import direct_window, neutral_masses
sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import key


def top_five(path, source):
    df = pd.read_parquet(path)
    df = df[df.score.gt(0)].copy()
    df[source] = df.groupby('molecule_id').score.rank(method='max',ascending=False)
    return df[df[source].le(5)][['molecule_id','metric_key',source]]


def run(panel, blind, hits_path, out):
    sims = ROOT/'exp01/results/novel'
    pool = top_five(sims/f'{panel}_lotus_ranked.parquet','lotus').merge(
        top_five(sims/f'{panel}_ice_ranked.parquet','ice'),on=['molecule_id','metric_key'])
    pool['rrf'] = 1/(10+pool.lotus) + 1/(10+pool.ice)
    by_query = {qid:g.set_index('metric_key').rrf.to_dict() for qid,g in pool.groupby('molecule_id')}
    masses = neutral_masses({panel:blind})
    views = [r for r in map(json.loads,hits_path.open(encoding='utf-8')) if r['panel']==panel]
    expected = set(pd.read_parquet(blind,columns=['molecule_id']).molecule_id)
    if len(views)!=len(expected) or {r['molecule_id'] for r in views}!=expected:
        raise ValueError('Spectra and botanical results describe different panels')
    records = []
    for r in views:
        mid = r['molecule_id']
        scores = by_query.get(mid,{})
        if not scores:
            continue
        for arm in ('anchored','anchored_shuffled'):
            votes = r[arm]['votes']
            if not votes or votes[0][1] <= sum(v for _,v in votes[1:]):
                continue
            genus = votes[0][0]
            observed = masses[panel,mid]
            matches = {}
            for c in direct_window(ROOT/'exp05/data/lotus_structures.parquet',{genus},observed):
                s = c['smiles']
                candidate_key = key(s)
                if candidate_key not in scores:
                    continue
                m = Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
                if any(abs(m - t) <= t*1e-5 for t in observed):
                    matches[candidate_key] = min(s,matches.get(candidate_key,s))
            for k,s in matches.items():
                records.append((mid,arm,k,s,scores[k],genus,bool(r[arm]['genus'])))
    cols = ['molecule_id','arm','metric_key','smiles','score','genus','already_two_extracts']
    pred = pd.DataFrame(records,columns=cols)
    grouping = pred.groupby(['molecule_id','arm']).score
    pred['rank'] = grouping.rank(method='min',ascending=False).astype(int)
    pred = pred[grouping.rank(method='max',ascending=False).le(3)]
    out.mkdir(exist_ok=True,parents=True)
    path = out/'predictions.parquet'
    pred.to_parquet(path,index=False)
    freeze = {'panel_sha256':hashlib.sha256(blind.read_bytes()).hexdigest(),
              'hits_sha256':hashlib.sha256(hits_path.read_bytes()).hexdigest(),
              'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':len(pred)}
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8')
    print(panel,len(pred),freeze['predictions_sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',required=True)
    for name in ('blind','hits','out'):
        p.add_argument('--'+name,required=True,type=Path)
    a = p.parse_args()
    run(a.panel,a.blind,a.hits,a.out)
