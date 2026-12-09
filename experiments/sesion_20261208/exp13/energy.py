"""Score identical candidates with measured and simulated energy profiles kept separate."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'exp09/runtime'))
from run import ADDUCT, PROTON, compare_rows, merge_profiles, prepare_scan, read_lotus


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def leader(keys, scores):
    winners = np.flatnonzero(scores == np.max(scores))
    return keys[winners[0]] if len(winners)==1 and scores[winners[0]] > 0 else None


def ice_scores(candidates, profiles, mz, weights, energy_index, precursor):
    arrays = []
    for c in candidates:
        profile = profiles[c['smiles']]
        chosen = profile if energy_index is None else [profile[energy_index]]
        arrays.append(merge_profiles(chosen,c['mass']))
    off = np.r_[0,np.cumsum([len(a[0]) for a in arrays])]
    return compare_rows(np.arange(len(arrays)),off,np.concatenate([a[0] for a in arrays]),
                        np.concatenate([a[1] for a in arrays]),mz,weights,precursor-1.5)


def predict(folder):
    pred = folder/'prediction'
    frozen = json.loads((pred/'predictions_manifest.json').read_bytes())
    blind = folder/'blind.parquet'
    assert frozen['query_sha256'] == digest(blind)
    for name, value in frozen['files'].items():
        assert digest(pred/name) == value
    selection = json.loads((pred/'selection_blind.json').read_bytes())
    profiles = json.loads((pred/'profiles_blind.json').read_bytes())
    original = {r['molecule_id']:r for r in json.loads((pred/'score_audit_blind.json').read_bytes())}
    lotus = read_lotus(ROOT/'exp01/data/lotus_pos')
    target = {c['smiles'] for r in selection.values() for c in r['candidates']}
    lookup = defaultdict(list)
    for pos, smiles in enumerate(lotus.smiles):
        if smiles in target:
            lookup[smiles].append(pos)
    result = {}
    for mid, scans in pd.read_parquet(blind).groupby('molecule_id'):
        sel, control = selection[mid], original[mid]
        item = dict(pooled=control['ice'] if control['agreement'] else None,
                    low=None, matched=None, extremes=None, usable_energies=[])
        result[mid] = item
        if control['status'] != 'scored':
            continue
        group = sel['candidates']
        keys = [r['key'] for r in group]
        # Retain the selected simulated structural representative in every energy.
        lrows = [np.array(lookup[c['smiles']],dtype=np.int64) for c in group]
        reference = sel['query_neutral_mass']+PROTON
        measured = []
        for r in scans.sort_values('energy').itertuples():
            mz, w = prepare_scan(r.precursor_mz,r.ms2_mzs,r.ms2_normalized_intensities)
            if len(mz):
                measured.append((r.energy,mz,w))
        lper = []
        for rows in lrows:
            scores = np.stack([compare_rows(rows,lotus.offset,lotus.mz,lotus.weight,mz,w,reference-1.5)
                               for _,mz,w in measured])
            lper.append(scores[:,np.argmax(scores.mean(axis=0))])
        lper = np.stack(lper,axis=1)
        np.testing.assert_allclose(lper.mean(axis=0),[c['lotus'] for c in group],rtol=1e-6,atol=1e-8)
        iper = np.stack([ice_scores(group,profiles,mz,w,min(range(3),key=lambda k:abs((20,40,60)[k]-e)),reference)
                         for e,mz,w in measured])
        per_energy = []
        for ls, ice in zip(lper,iper,strict=True):
            a, b = leader(keys,ls), leader(keys,ice)
            per_energy.append(a if a==b else None)
        item['usable_energies'] = [v[0] for v in measured]
        item['low'] = per_energy[0]
        if len(measured) >= 2:
            item['extremes'] = per_energy[0] if per_energy[0] == per_energy[-1] else None
        a, b = leader(keys,lper.mean(axis=0)), leader(keys,iper.mean(axis=0))
        item['matched'] = a if a==b else None
    dest = folder/'energy_predictions.json'
    content = json.dumps(result,sort_keys=True).encode()
    if dest.exists() and dest.read_bytes()!=content:
        raise ValueError('Changed frozen predictions')
    dest.write_bytes(content)
    (folder/'energy_receipt.json').write_text(json.dumps(dict(output=digest(dest),blind=digest(blind),
        shortlist=digest(pred/'predictions_manifest.json'),code=digest(Path(__file__)),protocol=digest(HERE/'PROTOCOL.md')),indent=2))
    print(folder.name, len(result), digest(dest),flush=True)


def score(folder):
    dest, label_file = folder/'energy_predictions.json',folder/'labels.csv'
    stamp = json.loads((folder/'energy_receipt.json').read_bytes())
    manifest = json.loads((folder/'manifest.json').read_bytes())
    assert stamp['output'] == digest(dest) and manifest['labels_sha256']==digest(label_file)
    labels = pd.read_csv(label_file).set_index('molecule_id').truth_metric_key
    rows = pd.DataFrame.from_dict(json.loads(dest.read_bytes()),orient='index').reindex(labels.index)
    report = {}
    for arm in ('pooled','low','matched','extremes'):
        calls = rows[arm].notna()
        correct = rows[arm].eq(labels)
        pooled = rows.pooled.eq(labels)
        report[arm] = dict(queries=len(labels),possible=manifest['eligible'],calls=int(calls.sum()),
                           correct=int(correct.sum()),wrong=int((calls&~correct).sum()),
                           gains_over_pooled=int((correct&~pooled).sum()),losses_to_pooled=int((~correct&pooled).sum()))
    (folder/'scores.json').write_text(json.dumps(report,indent=2))
    print(folder.name,json.dumps(report),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['predict','score'])
    parser.add_argument('panel',choices=['rypar','rypar_same_method','enveda'])
    args = parser.parse_args()
    (predict if args.step=='predict' else score)(HERE/args.panel)
