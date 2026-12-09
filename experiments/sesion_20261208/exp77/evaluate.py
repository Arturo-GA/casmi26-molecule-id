"""Open the single held-out label after validating all blind outputs."""

import sys

import pandas as pd

from replay import HERE,ROOT,BLIND,MANIFEST,hash_file,read,save

sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import key


def rank(values,truth):
    return values.index(truth)+1 if truth in values else None


def main():
    freeze_file = HERE/'final_blind_freeze.json'
    compact_proof = HERE/'blind_freeze.json'
    req = read(freeze_file)
    certified = read(compact_proof)
    if (req['prior']!=hash_file(compact_proof) or req['atlas']!=hash_file(HERE/'atlas_blind.json')
            or any(hash_file(HERE/name)!=value for name,value in certified['assets'].items())
            or req['code']!=hash_file(HERE/'replay.py') or req['rule']!=hash_file(HERE/'PROTOCOL.md')
            or certified['query']!=hash_file(BLIND)):
        raise ValueError('Frozen Exp77 predictions changed before revealing the identity')
    custody = BLIND.parent.parent/'custody'
    labels = custody/'labels.json'
    receipt = read(custody/'manifest.json')
    if hash_file(labels)!=receipt['labels_sha256'] or read(MANIFEST)!=receipt['blind']:
        raise ValueError('The held-out label does not match the frozen spectrum')
    row, = read(labels)
    truth = row['truth_metric_key']
    initial = read(HERE/'full1_blind.json')
    if initial['molecule_id']!=row['molecule_id'] or key(row['smiles'])!=truth:
        raise ValueError('Held-out identity does not match the anonymous query')
    full1 = {}
    for n,v in initial['by_source'].items():
        ordered = [k for k,_ in v['ordered']]
        spot = rank(ordered,truth)
        present = rank(ordered[:v['cutoff_count']],truth)
        match = v['ordered'][spot-1][1] if spot else None
        full1[n] = dict(unique=v['scored_connectivities'],margin_top25=v['cutoff_count'],rank_untruncated=spot,
                        rank_top25=present,rr25=1/present if present else 0.,best_catalogue_match=match)
    compact = read(HERE/'compact_blind.json')
    forward = {}
    for arm in ('actual','donor'):
        values = compact[arm]
        rank_top25 = rank([key(s) for s in values['candidate_list']],truth)
        entry = dict(status=values['status'],window_rows=values.get('window_rows',0),profiles=values.get('profiles',0),
                     true_rank=rank_top25,rr25=1/rank_top25 if rank_top25 else 0.,changes=values.get('changes'),
                     agreement=values.get('agreement'),matching_tail=sum(truth in g for g in values.get('tail_evidence',[])))
        for source in ('ice','isdb'):
            path = HERE/f'{arm}_{source}.parquet'
            if path.is_file():
                results = pd.read_parquet(path)
                exact = results[results.metric_key.eq(truth)]
                entry[source] = dict(unique=len(results),truth_rank_low=int(exact.rank_low.iloc[0]) if len(exact) else None,
                                     truth_rank_high=int(exact.rank_high.iloc[0]) if len(exact) else None,
                                     truth_score=float(exact.score.iloc[0]) if len(exact) else None,
                                     top_key=values.get(source+'_top'))
        forward[arm] = entry
    atlas = read(HERE/'atlas_blind.json')
    exact_source = pd.read_parquet(HERE/'catalogue.parquet')
    expected = read(HERE/'catalogue_freeze.json')
    pool_only = exact_source.loc[exact_source.source.eq('main_pool'),'smiles']
    source_has_truth = full1['core_pubchem']['rank_untruncated'] is not None
    result = dict(queries=1,name=row['name'],truth_metric_key=truth,pubchem_cid=row['pubchem_cid'],
                  train_identity_exposed=receipt['train_identity_exposed'],precursor_error_ppm=receipt['precursor_ppm'],
                  source_counts=expected['source_counts'],pubchem_core_has_truth=source_has_truth,
                  pool_raw_exact_rows=sum(key(s)==truth for s in pool_only),full1=full1,compact=forward,
                  atlas_status=atlas['status'],atlas_formula=atlas.get('formula'),donor_receipt=compact['donor_receipt'],
                  freeze=hash_file(freeze_file),labels_sha256=hash_file(labels))
    save('results.json',result)
    print(row['name'],full1,forward,'atlas',atlas['status'],flush=True)


if __name__=='__main__':
    main()
