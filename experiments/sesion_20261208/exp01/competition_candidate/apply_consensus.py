"""Rank intact molecules at runtime using both simulated-spectrum catalogues."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from metric_key import metric_key
from sim_core import Catalogue, make_queries, rank_catalogue, consensus


canonical = lru_cache(maxsize=None)(metric_key)


def bank(path, prefix):
    def array(name):
        return np.load(path / f'{prefix}{name}.npy', mmap_mode='r')
    if prefix:
        smiles = json.loads((path / 'par_smiles.json').read_bytes())
        return Catalogue(array('mass'), smiles, array('off'), array('mz'), array('w'))
    smiles = pd.read_parquet(path/'identities.parquet').smiles.to_list()
    return Catalogue(array('mass'), smiles, array('offset'), array('mz'), array('weight'))


def candidates(path, lotus_pos, lotus_neg, ice, arm):
    fields = ['molecule_id','precursor_mz','adduct','ms2_mzs','ms2_normalized_intensities']
    scans = pq.read_table(path, columns=fields).to_pylist()
    for scan in scans:
        scan['inchikey14'] = scan.pop('molecule_id')
        scan['normalized_smiles'] = None
    queries, _ = make_queries(scans, Path(__file__).resolve().parent)
    all_ranks = []
    for cats in ({'pos':bank(lotus_pos,''),'neg':bank(lotus_neg,'')},{'pos':bank(ice,'par_')}):
        rows = []
        rank_catalogue(queries,cats,rows.append)
        frame = pd.DataFrame(rows,columns=['molecule_id','smiles','mode','score'])
        frame = frame.groupby(['molecule_id','smiles','mode'],as_index=False).score.max()
        frame = frame.groupby(['molecule_id','smiles'],as_index=False).score.mean()
        frame['metric_key'] = frame.smiles.map(canonical)
        frame = frame.dropna(subset=['metric_key']).sort_values(['score','smiles'],ascending=[False,True],kind='stable')
        frame = frame.drop_duplicates(['molecule_id','metric_key']).sort_values(
            ['molecule_id','score','metric_key'],ascending=[True,False,True],kind='stable')
        all_ranks.append(frame)
    if arm == 'both_top5':
        prediction = consensus(*all_ranks)
    else:
        tops = [r[r.score.gt(0)].drop_duplicates('molecule_id') for r in all_ranks]
        prediction = tops[0].merge(tops[1][['molecule_id','metric_key']],on=['molecule_id','metric_key']).copy()
        prediction['rank'] = 1
    return queries, prediction[['molecule_id','smiles','rank']]


def insert(old, new, where):
    if new is None or new.empty:
        return old
    original = [s.strip() for s in old.split(';') if s.strip()]
    known = {canonical(s) for s in original}
    added = []
    unique_leader = False
    for _, group in new.groupby('rank',sort=True):
        records = {canonical(s):s for s in group.smiles if canonical(s) not in known}
        if None in records:
            raise ValueError('Invalid simulated candidate structure')
        if len(records) > 3-len(added):
            break
        if records and not added:
            unique_leader = len(records) == 1
        added.extend(records[k] for k in sorted(records))
        known.update(records)
    if not added:
        return old
    keep = original[:25-len(added)]
    if where == 'fifth' and unique_leader:
        return ';'.join(keep[:4] + added[:1] + keep[4:] + added[1:])
    return ';'.join(keep + added)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('query','base','lotus_pos','lotus_neg','ice','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--arm',choices=('both_top5','agreement'),required=True)
    p.add_argument('--where',choices=('tail','fifth'),required=True)
    p.add_argument('--proposal_file',type=Path)
    args = p.parse_args()
    base = pd.read_csv(args.base,dtype=str,keep_default_na=False)
    queries, pred = candidates(args.query,args.lotus_pos,args.lotus_neg,args.ice,args.arm)
    if list(base.columns)!=['molecule_id','smiles'] or base.molecule_id.duplicated().any() or set(base.molecule_id)!=set(queries):
        raise ValueError('Unexpected base submission rows')
    if args.proposal_file:
        pred.to_parquet(args.proposal_file,index=False)
    groups = dict(tuple(pred.groupby('molecule_id')))
    result = [insert(s,groups.get(mid),args.where) for mid,s in base.itertuples(index=False)]
    changed = sum(old!=new for old,new in zip(base.smiles,result,strict=True))
    if changed or args.output.resolve()!=args.base.resolve():
        base['smiles'] = result
        with NamedTemporaryFile(dir=args.output.parent,mode='w',encoding='utf-8',newline='',delete=False) as f:
            pending = Path(f.name)
            base.to_csv(f,index=False)
        pending.replace(args.output)
    print(json.dumps({'queries':len(queries),'proposals':len(pred),'changed':changed,'arm':args.arm,'where':args.where}),flush=True)


if __name__ == '__main__':
    main()
