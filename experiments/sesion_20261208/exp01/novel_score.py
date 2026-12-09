"""Describe two fixed simulators on novel panels and freeze their consensus proposals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from novel_panel import OUT, PANELS


def consensus(a, b):
    member_sets = []
    for name, rows in [('lotus', a), ('ice', b)]:
        positive = rows.loc[rows.score.gt(0)].copy()
        positive['source_rank'] = positive.groupby('molecule_id').score.rank(method='max', ascending=False)
        member_sets.append(positive.loc[positive.source_rank.le(5),
                                        ['molecule_id', 'metric_key', 'smiles', 'source_rank']].rename(
                                            columns={'smiles': name + '_smiles', 'source_rank': name}))
    pair = member_sets[0].merge(member_sets[1], on=['molecule_id','metric_key'])
    pair['rrf'] = 1/(10 + pair.lotus) + 1/(10 + pair.ice)
    pair['rank'] = pair.groupby('molecule_id').rrf.rank(method='min', ascending=False).astype(int)
    max_rank = pair.groupby('molecule_id').rrf.rank(method='max', ascending=False)
    pair = pair[max_rank.le(3)].copy()
    pair['arm'] = 'both_top5'
    return pair.rename(columns={'lotus_smiles':'smiles'})[['molecule_id','arm','rank','smiles']]


def main(panels,freeze_only):
    from metric_key import metric_key
    result = {}
    for panel, folder in panels.items():
        ranked = {source: pd.read_parquet(OUT / f'{panel}_{source}_ranked.parquet') for source in ('lotus', 'ice')}
        candidates = pd.read_parquet(OUT / f'{panel}_candidates.parquet')
        candidates = pd.concat([candidates, consensus(ranked['lotus'],ranked['ice'])], ignore_index=True)
        outfile = OUT / f'{panel}_all_proposals.parquet'
        freeze_file = OUT/f'{panel}_blind_freeze.json'
        if freeze_file.exists():
            receipt = json.loads(freeze_file.read_bytes())
            for path in (outfile,folder/'casmi_blind_panel.parquet',*[OUT/f'{panel}_{s}_ranked.parquet' for s in ranked]):
                if hashlib.sha256(path.read_bytes()).hexdigest()!=receipt[path.name]:
                    raise ValueError('Frozen input changed: '+path.name)
            pd.testing.assert_frame_equal(candidates,pd.read_parquet(outfile))
        else:
            candidates.to_parquet(outfile, index=False)
        if freeze_only:
            receipt = {str(path.name):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                       [outfile,folder/'casmi_blind_panel.parquet',*[OUT/f'{panel}_{s}_ranked.parquet' for s in ranked]]}
            if not freeze_file.exists():
                freeze_file.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            print(f'Frozen {panel}',len(candidates),receipt[outfile.name],flush=True)
            continue
        labels = pd.read_json(folder.parent / 'labels.json')[['molecule_id','truth_metric_key']]
        panel_result = {'molecules':len(labels)}
        details = labels.copy()
        for source, frame in ranked.items():
            match = frame.merge(labels, on='molecule_id')
            match = match.loc[match.metric_key.eq(match.truth_metric_key)]
            positive = match.loc[match.score.gt(0)]
            hits = positive.loc[positive['rank'].le(25)]
            details = details.merge(match[['molecule_id','rank','score']].rename(
                columns={'rank':source+'_rank','score':source+'_score'}),on='molecule_id',how='left')
            counts = frame.groupby('molecule_id').size()
            active = frame.loc[frame.score.gt(0)].groupby('molecule_id').size()
            ids = match.molecule_id
            harmonic = np.r_[0, np.cumsum(1 / np.arange(1,26))]
            expected = harmonic[np.minimum(active.reindex(ids,fill_value=0).to_numpy(),25)] / counts.loc[ids].to_numpy()
            panel_result[source] = {'in_window':len(match),'top1':int(hits['rank'].eq(1).sum()),
                'top25':len(hits),'mrr25':float((1/hits['rank']).sum()/len(labels)),
                'permuted_mrr25_expected': float(expected.sum()/len(labels))}
        candidates['metric_key'] = candidates.smiles.map(metric_key)
        guesses = candidates.merge(labels)
        for arm in ('agreement','lotus_margin','ice_margin','both_top5'):
            arm_rows = guesses.loc[guesses.arm.eq(arm)]
            correct = arm_rows.loc[arm_rows.metric_key.eq(arm_rows.truth_metric_key)]
            panel_result[arm] = {'armed':arm_rows.molecule_id.nunique(),'proposed':len(arm_rows),
                                 'exact':correct.molecule_id.nunique()}
        details.to_csv(OUT / f'{panel}_window_truth.csv', index=False)
        result[panel] = panel_result
    if not freeze_only:
        name = 'coverage.json' if panels==PANELS else f'{next(iter(panels))}_coverage.json'
        (OUT / name).write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2))


if __name__ == '__main__':
    import sys
    from retrieve import REPO
    sys.path.insert(0, str(REPO / 'tools'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name')
    parser.add_argument('--blind-folder',type=Path)
    parser.add_argument('--freeze-only',action='store_true')
    args = parser.parse_args()
    if bool(args.name) != bool(args.blind_folder) or (args.name and not args.name.isalnum()):
        parser.error('Supply an alphanumeric --name and --blind-folder together')
    main({args.name:args.blind_folder} if args.name else PANELS,args.freeze_only)
