"""Test the predicted MIST fingerprint on the complete formula-compatible spectral windows."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from formula_gate import HERE, ROOT, PANELS, formula


generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)


@lru_cache(maxsize=25000)
def active_bits(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.asarray(generator.GetFingerprint(mol).GetOnBits(), dtype=np.int32)


def run(panel, formula_source, step, model):
    folder = HERE/'fingerprints'
    output = HERE/'results'/'retrieval'
    if model != 'msg-noaug':
        folder /= model
        output /= model
    if formula_source != 'sim_consensus':
        folder /= formula_source
        output /= formula_source
    output.mkdir(parents=True, exist_ok=True)
    path = folder/f'{panel}.npz'
    if sha256(path.read_bytes()).hexdigest() != json.loads(path.with_suffix('.json').read_bytes())['output_sha256']:
        raise ValueError('Changed fingerprint file')
    sims = ROOT/'exp01/results/novel'
    dest = output/f'{panel}_ranked.parquet'
    sources = {s:pd.read_parquet(sims/f'{panel}_{s}_ranked.parquet') for s in ['lotus','ice']}
    if step == 'predict':
        candidate_rows = pd.concat([r[['molecule_id','metric_key','smiles']] for r in sources.values()]).sort_values('smiles')
        candidates = dict(tuple(candidate_rows.groupby('molecule_id')))
        records = []
        with np.load(path,allow_pickle=False) as pred:
            for mid, f, p in zip(pred['molecule_id'],pred['formula'],pred['probabilities'],strict=True):
                norm = np.linalg.norm(p)
                if norm == 0:
                    continue
                matches = {}
                for row in candidates[mid].itertuples():
                    if row.metric_key in matches or formula(row.smiles)[0] != f:
                        continue
                    idx = active_bits(row.smiles)
                    if len(idx):
                        matches[row.metric_key] = (row.smiles, float(np.sum(p[idx])/(norm*np.sqrt(len(idx)))))
                records.extend((mid,k,*pair) for k,pair in matches.items())
        df = pd.DataFrame(records,columns=['molecule_id','metric_key','smiles','mist_score'])
        grouping = df.groupby('molecule_id').mist_score
        df['rank_lo'] = grouping.rank(ascending=False,method='min').astype(int)
        df['rank_hi'] = grouping.rank(ascending=False,method='max').astype(int)
        df = df.sort_values(['molecule_id','rank_lo','metric_key']).reset_index(drop=True)
        if dest.exists():
            pd.testing.assert_frame_equal(df, pd.read_parquet(dest))
        else:
            df.to_parquet(dest,index=False)
        print(panel,len(df),sha256(dest.read_bytes()).hexdigest(),flush=True)
        return
    df = pd.read_parquet(dest)
    labels = pd.read_json(PANELS[panel]/'labels.json').set_index('molecule_id')
    tgt = df[df.metric_key.eq(df.molecule_id.map(labels.truth_metric_key))].set_index('molecule_id')
    comparison = labels[['truth_metric_key']].join(tgt[['rank_lo','rank_hi']],how='left')
    for s, rows in sources.items():
        c = rows[rows.score.gt(0) & rows.metric_key.eq(rows.molecule_id.map(labels.truth_metric_key))].set_index('molecule_id')
        comparison[s] = c['rank']
    with np.load(path,allow_pickle=False) as features:
        encoded = len(features['molecule_id'])
    result = dict(queries=len(labels),encoded=encoded,
                  eligible_with_candidates=df.molecule_id.nunique(),truth_in_candidates=len(tgt),
                  definite_top1=int(tgt.rank_hi.eq(1).sum()),definite_top5=int(tgt.rank_hi.le(5).sum()),
                  definite_top25=int(tgt.rank_hi.le(25).sum()),ties_on_truth=int(tgt.rank_lo.ne(tgt.rank_hi).sum()),
                  top25_neither_simulator_in_top25=int((comparison.rank_hi.le(25)&
                      ~comparison.lotus.le(25)&~comparison.ice.le(25)).sum()))
    comparison.to_csv(output/f'{panel}_comparison.csv')
    (output/f'{panel}_score.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(panel,json.dumps(result),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=PANELS)
    p.add_argument('step',choices=['predict','score'])
    p.add_argument('--formula-source',choices=['sim_consensus','base_majority'],default='sim_consensus')
    p.add_argument('--checkpoint',choices=['msg-noaug','msg-aug'],default='msg-noaug')
    args = p.parse_args()
    run(args.panel,args.formula_source,args.step,args.checkpoint)
