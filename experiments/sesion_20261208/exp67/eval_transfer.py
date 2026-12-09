"""Evaluate ENPKG candidate transfer with paired baselines and exposure checks."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from transfer import HERE, ROOT, METHODS, cohort, rank_key
from evaluate import Catalogues, official_rank, ranked_position, scorer


TRAIN = Path('C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/data/train.parquet')


def rr(rank):
    return 1/rank if rank and rank<=25 else 0.


def train_lookup(labels):
    keys = {r[k] for panel in labels.values() for r in panel.values() for k in ('query_raw_key','truth_metric_key')}
    refs = pd.read_parquet(TRAIN,columns=['inchikey14','ingest_lib'])
    indexed = refs[refs.inchikey14.isin(keys)].drop_duplicates()
    return {key:sorted(set(rows.ingest_lib)) for key,rows in indexed.groupby('inchikey14')}


def summarize(rows):
    data = dict(rows=len(rows),baseline_top25=sum(bool(r['base_rank']) for r in rows),
                cands=sum(r['candidates'] for r in rows),queries_with_cands=sum(bool(r['candidates']) for r in rows),
                in_sources=sum(bool(r['source']) for r in rows),
                by_source=Counter(src for row in rows for src in row['source']),
                omitted_in_sources=sum(not r['base_rank'] and bool(r['source']) for r in rows),
                omitted_in_train=sum(not r['base_rank'] and bool(r['train']) for r in rows),
                omitted_in_sources_train=sum(not r['base_rank'] and bool(r['source']) and bool(r['train']) for r in rows),
                omitted_outside_primary_catalogues=[r['name'] for r in rows if r['catalogues']==[] and not r['base_rank']],
                omitted_outside_covered=[r['name'] for r in rows if r['catalogues']==[] and r['source'] and not r['base_rank']],
                donor_available=sum(bool(r['donor']) for r in rows),
                base_mrr=float(np.mean([rr(r['base_rank']) for r in rows])) if rows else None)
    variants = {}
    for arm in METHODS:
        possible = [r for r in rows if r['pure'][arm] and r['pure'][arm]['worst']<=25]
        variants[arm]={'pure_top25':len(possible), 'pure_mrr25':float(np.mean([rr(r['pure'][arm]['worst'] if r['pure'][arm] else 0)
                                                                               for r in rows])) if rows else None,
                       'pure_omitted':[r['name'] for r in possible if not r['base_rank']],
                       'added':sum(bool(r['chosen'][arm]) for r in rows),
                       'rescues':[r['name'] for r in rows if r['rank'][arm] and not r['base_rank']],
                       'losses':[r['name'] for r in rows if r['base_rank'] and not r['rank'][arm]],
                       'delta_mrr25':float(np.mean([rr(r['rank'][arm])-rr(r['base_rank']) for r in rows])) if rows else None}
    data['arms']=variants
    return data


def main():
    manifest_path = HERE/'prediction_freeze.json'
    frozen = cohort.read(manifest_path)
    assert all(cohort.digest(ROOT/n)==value for n,value in frozen['paths'].items())
    packet = HERE/'sealed.json.gz'
    assert frozen['output']==cohort.digest(packet)
    pred = json.loads(gzip.decompress(packet.read_bytes()))
    labels = {panel:{r['molecule_id']:r for r in cohort.read(ROOT/path/'labels.json')} for panel,path in cohort.PANELS.items()}
    train = train_lookup(labels)
    catalogue = Catalogues()
    metric = scorer()['score']
    evaluated = {}
    for panel, items in pred.items():
        rows = []
        for mid,item in items.items():
            label = labels[panel][mid]
            truth = label['truth_metric_key']
            before = item['baseline']
            rank = before.index(truth)+1 if truth in before else 0
            known = item['candidates'].get(truth,{})
            exposure = sorted({lib for alias in (truth,label['query_raw_key']) for lib in train.get(alias,[])})
            attached = item['case']['donor']
            mass = item['case']['mass']
            catalogues = catalogue.membership(label['smiles'],truth,mass,[label['query_raw_key']]) if not rank else None
            obj = dict(panel=panel,id=mid,name=label['name'],truth=truth,donor=attached['id'] if attached else None,
                       base_rank=rank,source=known,candidates=len(item['candidates']),train=exposure,
                       catalogues=catalogues,source_classes={r:sum(r in s for s in item['candidates'].values())
                                                           for r in ('ms2mol','hybrid','cosmic')},
                       pure={},rank={},chosen={})
            solution = pd.DataFrame({'molecule_id':[mid],'smiles':[label['smiles']]})
            for arm,ranking in item['rankings'].items():
                choice = item['selected'][arm]
                pure = ranked_position([(key,value,0,smiles) for key,value,smiles in ranking],truth)
                if pure and pure['rank']<=25:
                    exact_row = ranking[pure['rank']-1]
                    assert official_rank(metric,solution,mid,[exact_row[2]])==1
                new_rank = rank
                if choice is not None:
                    if choice[0]==truth:
                        assert official_rank(metric,solution,mid,[choice[2]])==1
                        new_rank = min(25,len(before)+1)
                    elif rank==25:
                        new_rank = 0
                obj['pure'][arm]=pure
                obj['rank'][arm]=new_rank
                obj['chosen'][arm]=choice
            rows.append(obj)
        evaluated[panel]=rows
        print(panel,len(rows),sum(r['candidates'] for r in rows),
              sum(bool(r['source']) for r in rows),sum(not r['base_rank'] and bool(r['source']) for r in rows),flush=True)
    combined = [r for records in evaluated.values() for r in records]
    cohort.dump(HERE/'evaluation.json',dict(prediction=cohort.digest(manifest_path), catalogue_checks=catalogue.paths,
                pubchem_unindexed_rows=catalogue.unmatched,train_source=TRAIN.as_posix(), train_sha256=cohort.digest(TRAIN),
                panel={p:summarize(rows) for p,rows in evaluated.items()},all=summarize(combined), records=combined))


if __name__ == '__main__':
    main()
