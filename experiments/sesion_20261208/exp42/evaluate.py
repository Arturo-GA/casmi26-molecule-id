"""Score the frozen residual-core and donor arms against official identities."""

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3

import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger

from index import EXP38, HERE, ROOT, digest
from census import CATALOGUE, PANELS, metric_key, product


BASE = {
    'rypar':ROOT/'exp03/base531/results',
    'ciead':ROOT/'exp03/base531/ciead/results',
    'myco':ROOT/'exp07/base531/results',
}
ARMS = ('real','donor','availability')
MODES = ('genin','congener')


def ranks(scores, truth):
    if truth not in scores:
        return None
    value = scores[truth]
    return [1+sum(s>value for s in scores.values()),sum(s>=value for s in scores.values())]


def leader(scores):
    if not scores:
        return None
    value = max(scores.values())
    leaders = [key for key, score in scores.items() if score==value]
    return leaders[0] if len(leaders)==1 else None


def identities(candidates, parts, known):
    scores = {arm:{} for arm in ARMS}
    empirical = {}
    for core,acyl,real,donor,supports in candidates:
        left,right = parts['cores'][core],parts['acyls'][acyl]
        generated = product(left['smiles'],right['smiles'])
        if generated is None or generated[0] in known:
            continue
        key,smiles,mass = generated
        if abs(mass-left['mass']-right['mass'])>1e-6:
            continue
        scores['availability'][key] = 1.
        empirical.setdefault(key,dict(smiles=smiles))
        for arm, hit in (('real',real),('donor',donor)):
            if hit and hit[0] > scores[arm].get(key,0.):
                scores[arm][key] = hit[0]
                empirical[key][arm] = dict(cosine=hit[0],matched=hit[1],coverage=hit[2],
                                           spectrum=hit[3],reference=hit[4],ref_products=supports)
    return scores,empirical


def main():
    RDLogger.DisableLog('rdApp.*')
    frozen = json.loads((HERE/'freeze.json').read_bytes())
    assert frozen['code']==digest(HERE/'score.py')
    assert frozen['exp38']==digest(EXP38/'freeze.json')
    assert frozen['index']==digest(HERE/'index_receipt.json')
    assert frozen['congeners']==digest(HERE/'congener_receipt.json')
    previous = json.loads((EXP38/'results.json').read_bytes())
    old_exact = {p:{r['molecule_id']:r for r in v['exact']} for p,v in previous.items()}
    parts = json.loads((EXP38/'parts.json').read_bytes())
    known = set(pq.read_table(CATALOGUE,columns=['scorer_key'])['scorer_key'].to_pylist())
    measurements = {}
    dbpath = ROOT/'exp01/results/metric_keys.sqlite'
    with sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True) as db:
        @lru_cache(None)
        def official(smiles):
            row = db.execute('SELECT k FROM metric WHERE s=?',(smiles,)).fetchone()
            return row[0] if row is not None else metric_key(smiles)

        for panel, directory in PANELS.items():
            path = HERE/f'{panel}_scores.jsonl'
            assert digest(path)==frozen['panels'][panel]['output_sha']
            labels = {r['molecule_id']: r for r in json.loads((directory/'labels.json').read_bytes())}
            rows = {r['molecule_id']:r for line in path.read_bytes().splitlines() if (r:=json.loads(line))}
            assert labels.keys()==rows.keys()
            baseline = None
            if panel in BASE:
                replay = BASE[panel]/'replay_ranked.csv'
                assert digest(replay)==json.loads((BASE[panel]/'replay_audit.json').read_bytes())['final_sha']
                baseline = pd.read_csv(replay,dtype=str,keep_default_na=False).set_index('molecule_id').smiles
                assert labels.keys()==set(baseline.index)
            counts = {mode:{arm:Counter(queries=len(rows)) for arm in ARMS} for mode in MODES}
            cases = []
            for mid,row in rows.items():
                label = labels[mid]
                truth = label['truth_metric_key']
                test = dict(molecule_id=mid,name=label['name'],sample=label.get('source_sample_id'),truth_key=truth,
                            exp38_truth_has_acyl_signal=bool(old_exact[panel].get(mid,{}).get('exact_scores',{}).get('spectral')))
                before = None
                for mode in MODES:
                    scores, empirical = identities(row[mode],parts,known)
                    mode_result = {}
                    for arm in ARMS:
                        ranked = scores[arm]
                        target = ranks(ranked,truth)
                        top = leader(ranked)
                        count = counts[mode][arm]
                        count.update(covered=bool(ranked),candidates=len(ranked),exact=target is not None,
                                     exact_unique=top==truth,unique=top is not None)
                        if baseline is not None and top:
                            if before is None:
                                before = [official(s.strip()) for s in baseline[mid].split(';')]
                            after = before[:24]+[top] if top not in before else before
                            old = before.index(truth)+1 if truth in before else 0
                            new = after.index(truth)+1 if truth in after else 0
                            count.update(new_tails=after!=before,rescued=not old and bool(new),lost=bool(old) and not new)
                            count['delta_mrr'] += ((1/new if new else 0.) - (1/old if old else 0.))/len(rows)
                        mode_result[arm] = dict(candidates=len(ranked),exact_rank=target,unique_leader=top)
                    if truth in empirical:
                        mode_result['truth_evidence'] = empirical[truth]
                    test[mode] = mode_result
                cases.append(test)
            out = HERE/f'{panel}_evaluated.jsonl'
            out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases),encoding='utf-8')
            measurements[panel] = dict(arms=counts,paired_baseline=baseline is not None,output_sha=digest(out),
                                       original_exact_core_coverage=[r for r in cases if r['exp38_truth_has_acyl_signal']],
                                       any_supported_truth=[r for r in cases if any('truth_evidence' in r[act] for act in MODES)])
            print(panel,counts,flush=True)
    (HERE/'results.json').write_text(json.dumps(measurements,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
