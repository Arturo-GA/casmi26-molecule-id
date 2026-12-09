"""Measure frozen MFSA list and forward-ranking effects with labeled standards."""

from collections import defaultdict
from statistics import mean

import pandas as pd
from rdkit import Chem

from mfsa_transfer import EXP57, HERE, MFSA, canonical, digest, freeze, rank, read


def effects(rows):
    def rr(position):
        return 1/position if position else 0.

    def names(condition):
        return [row['name'] for row in rows if condition(row['original_rank'],row['list_rank'])]

    return dict(n=len(rows), lists_changed=sum(r['list_changed'] for r in rows),
                top1=sum(r['list_rank']==1 for r in rows), top25=sum(bool(r['list_rank']) for r in rows),
                original_mrr=mean(rr(r['original_rank']) for r in rows), mrr=mean(rr(r['list_rank']) for r in rows),
                delta_mrr=mean(rr(r['list_rank'])-rr(r['original_rank']) for r in rows),
                leaders_gained=names(lambda before,after: before!=1 and after==1),
                leaders_lost=names(lambda before,after: before==1 and after!=1),
                rescues=names(lambda before,after: not before and after),
                losses=names(lambda before,after: before and not after),
                forward_covered=sum(r['forward_worst_rank'] is not None for r in rows),
                forward_top1=sum(r['forward_worst_rank']==1 for r in rows),
                forward_top5=sum(r['forward_worst_rank'] is not None and r['forward_worst_rank']<=5 for r in rows),
                forward_top25=sum(r['forward_worst_rank'] is not None and r['forward_worst_rank']<=25 for r in rows),
                forward_mrr=mean(rr(r['forward_worst_rank']) for r in rows))


def training_exposure(labels):
    raw = set(read(EXP57/'train_keys.json'))
    file = EXP57/'training_spectra.parquet'
    cert = read(EXP57/'learning.json')
    if digest(file)!=cert['cohort']:
        raise ValueError('Training identity source differs from learned model receipt')
    candidates = pd.read_parquet(file,columns=['inchikey14','normalized_smiles','ingest_lib'])
    trained = candidates[candidates.ingest_lib.eq('enveda-180') & candidates.inchikey14.isin(raw)].drop_duplicates('inchikey14')
    if set(trained.inchikey14)!=raw or len(trained)!=cert['training_structures']:
        raise ValueError('Training keys do not match model receipt')
    official = set(trained.normalized_smiles.map(canonical).dropna())
    overlaps = defaultdict(list)
    for mid, label in labels.items():
        mol = Chem.MolFromSmiles(label['smiles'])
        if mol is None:
            raise ValueError('A published MFSA label is not legible')
        if Chem.MolToInchiKey(mol).split('-')[0] in raw:
            overlaps[mid].append('raw')
        if label['truth_metric_key'] in official:
            overlaps[mid].append('official')
    return dict(overlaps), dict(training_keys=digest(EXP57/'train_keys.json'), training_spectra=digest(file))


def main():
    receipt = read(HERE/'blind_freeze.json')
    files = dict(lists=HERE/'blind_lists.json', forward=HERE/'forward_blind.parquet', parity=HERE/'native_parity.json')
    if any(digest(path)!=receipt[k] for k,path in files.items()):
        raise ValueError('Blind adapted lists or native parity changed before evaluation')
    path = MFSA/'labels.json'
    if digest(path)!=read(MFSA/'cohort_manifest.json')['labels_sha256']:
        raise ValueError('Frozen independent labels changed')
    labels = {r['molecule_id']:r for r in read(path)}
    out = read(files['lists'])
    if any(set(seq)!=set(labels) for seq in out.values()):
        raise ValueError('Blind predictions and labels cover different MFSA identities')
    overlap, training_hashes = training_exposure(labels)
    data = pd.read_parquet(files['forward']).set_index(['arm','molecule_id','metric_key'])
    paired = defaultdict(list)
    for mid, label in labels.items():
        truth = label['truth_metric_key']
        native = out['native'][mid]
        for arm, by_query in out.items():
            match = (arm,mid,truth)
            old = rank(native,truth)
            new = rank(by_query[mid],truth)
            paired[arm].append(dict(molecule_id=mid,name=label['name'],family=label['category'],
                                    list_changed=by_query[mid]!=native,original_rank=int(old),list_rank=int(new),
                                    forward_best_rank=int(data.at[match,'rank_low']) if match in data.index else None,
                                    forward_worst_rank=int(data.at[match,'rank_high']) if match in data.index else None,
                                    forward_score=float(data.at[match,'score']) if match in data.index else None,
                                    direct_train_overlap=overlap.get(mid,[])))
    total = {arm:effects(records) for arm,records in paired.items()}
    unseen = {arm:effects([r for r in rows if not r['direct_train_overlap']]) for arm,rows in paired.items()}
    freeze(HERE/'results.json',dict(total=total,independent=unseen,overlap=overlap,coverage=read(files['parity'])['coverage'],
                                    labels_sha=digest(path), blind_sha=digest(HERE/'blind_freeze.json'),
                                    training_hashes=training_hashes,rows=dict(paired)))
    print(total,flush=True)


if __name__ == '__main__':
    main()
