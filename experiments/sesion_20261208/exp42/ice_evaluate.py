"""Evaluate frozen ICEBERG residual groups and the donor control."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import sqlite3

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from ice_run import RUN, read, write
from index import EXP38, HERE, ROOT, digest
from census import PANELS, metric_key


BASE = {'rypar':ROOT/'exp03/base531/results','ciead':ROOT/'exp03/base531/ciead/results',
        'myco':ROOT/'exp07/base531/results'}


def rank_interval(scores,truth):
    if truth not in scores:
        return None
    score = scores[truth]
    return [1+sum(x>score for x in scores.values()),sum(x>=score for x in scores.values())]


def leader(scores):
    top = max(scores.values(),default=0.)
    winners = [key for key,value in scores.items() if value==top] if top else []
    return winners[0] if len(winners)==1 else None


@lru_cache(None)
def formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def main():
    RDLogger.DisableLog('rdApp.*')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage-only',action='store_true')
    args = parser.parse_args()
    manifest = read(RUN/'inputs_freeze.json')
    assert manifest['exp38']==digest(EXP38/'freeze.json')
    scored = None if args.coverage_only else read(RUN/'prediction_freeze.json')
    if scored is not None:
        assert scored['code']==digest(HERE/'ice_score.py')
        assert scored['profiles']==digest(RUN/'profiles_freeze.json')
        assert scored['groups']==digest(RUN/'inputs_freeze.json')
    results = {}
    dbpath = ROOT/'exp01/results/metric_keys.sqlite'
    with sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True) as db:
        @lru_cache(None)
        def official(smiles):
            row = db.execute('SELECT k FROM metric WHERE s=?',(smiles,)).fetchone()
            return row[0] if row is not None else metric_key(smiles)

        for panel, directory in PANELS.items():
            groupfile = RUN/f'{panel}_groups.jsonl'
            assert digest(groupfile)==manifest['panels'][panel]['sha256']
            population = {r['molecule_id']:r for line in groupfile.read_bytes().splitlines() if (r:=json.loads(line))}
            labels = {r['molecule_id']:r for r in read(directory/'labels.json')}
            assert labels.keys()==population.keys()
            baseline = None
            stats = {arm:Counter(queries=len(labels)) for arm in ('acyl','real','donor')}
            if scored is not None:
                path = RUN/f'{panel}_scores.json'
                assert scored['scores'][panel]['sha']==digest(path)
                scores = read(path)
                if panel in BASE:
                    replay = BASE[panel]/'replay_ranked.csv'
                    assert digest(replay)==read(BASE[panel]/'replay_audit.json')['final_sha']
                    baseline = pd.read_csv(replay,dtype=str,keep_default_na=False).set_index('molecule_id').smiles
            covered = []
            calls = []
            formula_covered = 0
            for mid, label in labels.items():
                truth = label['truth_metric_key']
                group = population[mid]['group']
                chemistry = formula(label['smiles'])
                formula_covered += chemistry is not None and any(formula(r['smiles'])==chemistry for r in group)
                if any(r['key']==truth for r in group):
                    covered.append(dict(molecule_id=mid,name=label['name'],truth=truth,
                                        identities=len({r['key'] for r in group})))
                if scored is None:
                    continue
                row = scores[mid]
                entry = dict(molecule_id=mid,name=label['name'],case=label.get('source_sample_id'),complete=row['complete'])
                old = None
                for arm in stats:
                    qualified = {key:value[arm][0] if arm!='acyl' else value[arm] for key,value in row['scores'].items()
                                 if arm in value and row['complete']}
                    top = leader(qualified)
                    truth_rank = rank_interval(qualified,truth)
                    entry[arm] = dict(covered=len(qualified),exact_rank=truth_rank,leader=top)
                    counts = stats[arm]
                    counts.update(covered=bool(qualified),candidates=len(qualified),unique=top is not None,
                                  correct_unique=top==truth,exact=truth_rank is not None)
                    if top and baseline is not None:
                        if old is None:
                            old = [official(s.strip()) for s in baseline[mid].split(';')]
                        new = old[:24]+[top] if top not in old else old
                        before = old.index(truth)+1 if truth in old else 0
                        after = new.index(truth)+1 if truth in new else 0
                        counts.update(new_tails=new!=old,rescued=not before and bool(after),lost=bool(before) and not after)
                        counts['delta_mrr']+=((1/after if after else 0.)-(1/before if before else 0.))/len(labels)
                calls.append(entry)
            result = dict(queries=len(labels),frozen_groups=manifest['panels'][panel]['positive_queries'],
                          true_formula_covered=formula_covered,
                          eligible_truth=covered,arms=stats if scored is not None else None)
            if scored is not None:
                path = RUN/f'{panel}_evaluated.json'
                write(path,calls)
                result['evaluated_sha'] = digest(path)
                result['eligible_cases'] = [case for case in calls if any(r['molecule_id']==case['molecule_id'] for r in covered)]
            results[panel] = result
            print(panel,'eligible exact',len(covered),stats if scored is not None else '',flush=True)
    write(RUN/('coverage_ceiling.json' if args.coverage_only else 'results.json'),results)


if __name__=='__main__':
    main()
