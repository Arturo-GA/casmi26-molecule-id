"""Choose the de novo pilot and its mass-matched fingerprint control without labels."""
import argparse
from hashlib import sha256
import json

import numpy as np

from formula_gate import HERE, PANELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',choices=['msg-noaug','msg-aug'],default='msg-noaug')
    model = parser.parse_args().checkpoint
    base = HERE/'fingerprints'
    folder = HERE/'pilot'
    if model != 'msg-noaug':
        base /= model
        folder /= model
    chosen = []
    sources = {}
    for panel in PANELS:
        path = base/f'{panel}.npz'
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != json.loads(path.with_suffix('.json').read_bytes())['output_sha256']:
            raise ValueError('Unverified MIST predictions')
        import pandas as pd
        masses = pd.read_csv(HERE/'results'/f'{panel}_sim_predictions.csv').set_index('molecule_id').median_mass
        with np.load(path,allow_pickle=False) as features:
            ids = features['molecule_id'].tolist()
            selected = sorted(ids,key=lambda m:sha256(('frigid36-v1|'+m).encode()).digest())[:12]
            for mid in selected:
                candidates = [v for v in ids if v != mid]
                donor = min(candidates, key=lambda v:(abs(masses[v]-masses[mid]), v))
                chosen.append(dict(panel=panel,mid=mid,donor=donor,formula=str(features['formula'][ids.index(mid)]),
                                   real=features['probabilities'][ids.index(mid)],
                                   control=features['probabilities'][ids.index(donor)]))
            sources[panel] = digest
    query_list = [{k:r[k] for k in ['panel','mid','donor','formula']} for r in chosen]
    if model != 'msg-noaug':
        prior = json.loads((HERE/'pilot/freeze.json').read_bytes())['query_list']
        if prior != query_list:
            raise ValueError('Changed pilot selection')
        identical = [r['mid'] for r in chosen if np.array_equal(r['real']>=.187,r['control']>=.187)]
        if identical:
            raise ValueError(f'Indistinguishable control fingerprints: {identical}')
    folder.mkdir(parents=True,exist_ok=True)
    for arm in ['real','control']:
        dest = folder/f'{arm}.npz'
        values = dict(molecule_id=np.asarray([r['mid'] for r in chosen]),
                      formula=np.asarray([r['formula'] for r in chosen]),
                      probabilities=np.stack([r[arm] for r in chosen]))
        if dest.exists():
            with np.load(dest,allow_pickle=False) as old:
                for k,v in values.items():
                    np.testing.assert_array_equal(old[k],v)
        else:
            np.savez_compressed(dest,**values)
    report = dict(source_hashes=sources,query_list=query_list,
                  arm_hashes={arm:sha256((folder/f'{arm}.npz').read_bytes()).hexdigest() for arm in ['real','control']})
    (folder/'freeze.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(len(chosen),report['arm_hashes'],flush=True)


if __name__ == '__main__':
    main()
