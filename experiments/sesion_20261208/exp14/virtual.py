"""Frozen fingerprint reranking of public virtual products against the incumbent list."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'exp03'),str(ROOT/'exp11')]
from evaluate_rescues import evaluate, key, summarize
from formula_gate import BASE, PANELS, formula
from rank_mist import active_bits


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def predict(panel):
    base = BASE[panel]/'replay_ranked.csv'
    vt = BASE[panel]/'vt_lists.json'
    blind = PANELS[panel]/'blind/casmi_blind_panel.parquet'
    receipt = json.loads((BASE[panel]/'replay_audit.json').read_bytes())
    if digest(base) != receipt['final_sha'] or digest(blind) != receipt['query_sha']:
        raise ValueError('Unverified replay')
    features = ROOT/'exp11/fingerprints/msg-aug/base_majority'/f'{panel}.npz'
    stamp = json.loads(features.with_suffix('.json').read_bytes())
    if digest(features) != stamp['output_sha256'] or stamp['panel_sha256'] != digest(blind):
        raise ValueError('Unverified MIST output')
    measure = pd.read_csv(ROOT/'exp11/results'/f'{panel}_paired_predictions.csv').set_index('molecule_id').median_mass
    if digest(ROOT/'exp11/results'/f'{panel}_paired_predictions.csv') != stamp['input_formula_sha256']:
        raise ValueError('Changed inferred formulas')
    with np.load(features, allow_pickle=False) as file:
        masses = {}
        probabilities = {}
        for mid, f, proba in zip(file['molecule_id'],file['formula'],file['probabilities'],strict=True):
            masses[mid] = f
            probabilities[mid] = proba / np.linalg.norm(proba)
    virtual = json.loads(vt.read_bytes())
    base_df = pd.read_csv(base,dtype=str,keep_default_na=False)
    if not set(virtual) <= set(base_df.molecule_id) or not base_df.molecule_id.is_unique:
        raise ValueError('Unmatched virtual query IDs')
    predictions, detail = [], []
    for mid, ss in base_df.itertuples(index=False):
        originals = {key(s.strip()) for s in ss.split(';') if s.strip()}
        source = virtual.get(mid,{}).get('smiles',[])
        if len(source)>50:
            raise ValueError('Unexpected number of virtual entries')
        if mid not in probabilities:
            continue
        there = [v for v in probabilities if v != mid]
        if not there:
            continue
        donor = min(there,key=lambda v:(abs(measure[v]-measure[mid]),v))
        for arm, proba in (('real',probabilities[mid]),('shuffled',probabilities[donor])):
            best = {}
            for s in [*ss.split(';'),*source]:
                s = s.strip()
                if not s or formula(s)[0] != masses[mid]:
                    continue
                k, bits = key(s),active_bits(s)
                if not k or not len(bits):
                    continue
                score = float(proba[bits].sum()/np.sqrt(len(bits)))
                if k not in best or (score,s) > best[k]:
                    best[k] = (score,s)
            ordered = sorted(best,key=lambda k:(-best[k][0],k))
            if not ordered:
                continue
            for k in ordered:
                detail.append((mid,arm,k,best[k][0],k in originals))
            top = ordered[0]
            if len(ordered)>=2 and best[top][0]>best[ordered[1]][0] and top not in originals and originals & best.keys():
                predictions.append((mid,arm,1,best[top][1]))
    dest = HERE/panel
    dest.mkdir(exist_ok=True)
    inputs = [base,vt,blind,features,HERE/'PROTOCOL.md',Path(__file__)]
    receipt = {str(path.relative_to(ROOT)):digest(path) for path in inputs}
    outputs = {
        'proposals':pd.DataFrame(predictions,columns=['molecule_id','arm','rank','smiles']),
        'window':pd.DataFrame(detail,columns=['molecule_id','arm','key','score','in_base']),
    }
    for name,df in outputs.items():
        path = dest/f'{name}.parquet'
        if path.is_file():
            pd.testing.assert_frame_equal(df,pd.read_parquet(path))
        else:
            df.to_parquet(path,index=False)
        receipt[name] = digest(path)
    manifest = dest/'freeze.json'
    if manifest.is_file() and json.loads(manifest.read_bytes()) != receipt:
        raise ValueError('Frozen files changed')
    manifest.write_text(json.dumps(receipt,indent=2))
    print(panel,'virtual rows',len(detail),'proposals',len(predictions),flush=True)


def score(panel):
    dest = HERE/panel
    stamp = json.loads((dest/'freeze.json').read_bytes())
    for name in ('proposals','window'):
        if digest(dest/f'{name}.parquet')!=stamp[name]:
            raise ValueError('Changed proposals')
    for f,h in stamp.items():
        if f not in ('proposals','window') and digest(ROOT/f)!=h:
            raise ValueError('Changed input '+f)
    proposals = pd.read_parquet(dest/'proposals.parquet')
    labels = pd.read_json(PANELS[panel]/'labels.json')
    base = pd.read_csv(BASE[panel]/'replay_ranked.csv',dtype=str,keep_default_na=False)
    vt = json.loads((BASE[panel]/'vt_lists.json').read_bytes())
    paired = evaluate(labels,base,proposals,['real','shuffled'])
    paired.to_csv(dest/'paired.csv',index=False)
    window = pd.read_parquet(dest/'window.parquet')
    window['rank'] = window.groupby(['molecule_id','arm']).score.rank(method='max',ascending=False)
    labelmap = labels.set_index('molecule_id').truth_metric_key
    missed = set(paired.loc[paired.original_rank.eq(0),'molecule_id'])
    present = {mid for mid,entry in vt.items() if labelmap[mid] in {key(s) for s in entry.get('smiles',[])}}
    result = dict(virtual_queries=len(vt),truth_in_virtual=len(present),base_misses=len(missed),
                  base_misses_in_virtual=sorted(missed & present),arms={})
    for arm, subset in paired.groupby('arm'):
        exact = window[window.arm.eq(arm)&window.key.eq(window.molecule_id.map(labelmap)) & window.molecule_id.isin(missed & present)]
        result['arms'][arm] = dict(activations=int(proposals.arm.eq(arm).sum()),
                                   eligible_virtual_miss_ranks={mid:int(r) for mid,r in exact[['molecule_id','rank']].itertuples(index=False)},
                                   policies={rule:summarize(g) for rule,g in subset.groupby('rule')})
    (dest/'scores.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(panel,json.dumps(result),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=['predict','score'])
    p.add_argument('panel',choices=PANELS)
    a = p.parse_args()
    (predict if a.step=='predict' else score)(a.panel)
