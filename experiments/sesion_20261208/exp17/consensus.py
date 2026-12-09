"""Evaluate whether a third spectral vote adds precision over two correlated simulators."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'exp11'), str(ROOT / 'exp09'), str(ROOT / 'exp03')]
from evaluate_rescues import key, summarize
from formula_gate import BASE, PANELS
from rank_mist import active_bits
from score_promotions import measure


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(panel):
    out = HERE / panel
    out.mkdir(exist_ok=True)
    direct_dir = ROOT / 'exp09/outputs' / panel
    winner_file = direct_dir / 'predictions_blind.json'
    manifest = json.loads((direct_dir / 'predictions_manifest.json').read_bytes())
    mist_dir = ROOT / 'exp11/results/retrieval/msg-aug'
    ranked_file = mist_dir / f'{panel}_ranked.parquet'
    mist_receipt = json.loads((mist_dir / f'{panel}_agreement_receipt.json').read_bytes())
    blind = PANELS[panel] / 'blind/casmi_blind_panel.parquet'
    features = ROOT / 'exp11/fingerprints/msg-aug' / f'{panel}.npz'
    if (digest(winner_file) != manifest['files'][winner_file.name] or digest(blind) != manifest['query_sha256']
            or digest(ranked_file) != mist_receipt[ranked_file.name] or digest(features) !=
            json.loads(features.with_suffix('.json').read_bytes())['output_sha256']):
        raise ValueError('Input integrity failure')
    winners = {mid: key(s) for mid, s in json.loads(winner_file.read_bytes()).items()}
    with np.load(features, allow_pickle=False) as data:
        probs = dict(zip(data['molecule_id'], data['probabilities'], strict=True))
    frames = pd.read_parquet(blind)
    mz = frames[frames.adduct.eq('[M+H]+')].groupby('molecule_id').precursor_mz.median()
    ranks = pd.read_parquet(ranked_file)
    proposals = []
    for mid, group in ranks.groupby('molecule_id'):
        if mid not in winners or mid not in probs:
            continue
        donor = min((v for v in probs if v != mid), key=lambda v: (abs(mz[mid] - mz[v]), v))
        for arm, src in [('real', mid), ('shuffled', donor)]:
            sim = probs[src] / np.linalg.norm(probs[src])
            values = []
            for row in group.itertuples():
                bits = active_bits(row.smiles)
                values.append(float(sim[bits].sum() / np.sqrt(len(bits))))
            values = np.asarray(values)
            positions = np.flatnonzero(values == values.max())
            prediction = group.iloc[positions[0]].metric_key if len(positions) == 1 else None
            if arm == 'real':
                recorded = list(group.loc[group.rank_hi.eq(1), 'metric_key'])
                if recorded != ([prediction] if prediction else []):
                    raise ValueError('Recomputed fingerprint leader differs')
            if prediction == winners[mid]:
                proposals.append({'arm': arm, 'molecule_id': mid, 'candidate': prediction})
    output = out / 'predictions.csv'
    payload = pd.DataFrame(proposals, columns=['arm', 'molecule_id', 'candidate']).to_csv(index=False,
                                                                                           lineterminator='\n').encode()
    if output.is_file() and output.read_bytes() != payload:
        raise ValueError('Frozen proposals changed')
    output.write_bytes(payload)
    paths = [features, winner_file, ranked_file, blind, output, HERE / 'PROTOCOL.md', Path(__file__)]
    (out / 'freeze.json').write_text(json.dumps({str(p.relative_to(ROOT)): digest(p) for p in paths}, indent=2))


def score(panel):
    out = HERE / panel
    for path, expected in json.loads((out / 'freeze.json').read_bytes()).items():
        if digest(ROOT / path) != expected:
            raise ValueError('Unverified experiment input')
    truth = pd.read_json(PANELS[panel] / 'labels.json').set_index('molecule_id').truth_metric_key
    exposed = json.loads((ROOT / 'exp11/results/msg_aug_structure_overlap.json').read_bytes())
    known = truth.isin(exposed['panel_overlap'][panel]['keys'])
    preds = pd.read_csv(out / 'predictions.csv')
    base_path = BASE[panel] / 'replay_ranked.csv'
    base = None
    if base_path.is_file() and (base_path.parent / 'replay_audit.json').is_file():
        manifest = json.loads((base_path.parent / 'replay_audit.json').read_bytes())
        if (digest(base_path) != manifest['final_sha'] or digest(PANELS[panel] / 'blind/casmi_blind_panel.parquet')
                != manifest['query_sha']):
            raise ValueError('Baseline integrity failure')
        base = pd.read_csv(base_path, keep_default_na=False)
    summary = {}
    for arm in ('real', 'shuffled'):
        pred = preds[preds.arm.eq(arm)].set_index('molecule_id').candidate
        exact = pred.eq(truth.reindex(pred.index))
        result = dict(n=len(truth), calls=len(pred), exact=int(exact.sum()),
                      calls_unexposed=int((~known.reindex(pred.index)).sum()),
                      exact_unexposed=int((~known.reindex(pred.index) & exact).sum()))
        if base is not None:
            apply = {}
            for mid, s in base.itertuples(index=False):
                top = [key(v.strip()) for v in s.split(';')[:5]]
                if mid in pred and pred[mid] != top[0] and pred[mid] in top[1:]:
                    apply[mid] = pred[mid]
            paired, metrics = measure(base, truth, apply)
            paired.to_csv(out / f'{arm}_paired.csv', index=False)
            result.update(vs_base=metrics, unexposed=summarize(paired[~paired.molecule_id.map(known)]))
        summary[arm] = result
    (out / 'scores.json').write_text(json.dumps(summary, indent=2))
    print(panel, json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=['freeze', 'score'])
    p.add_argument('panel', choices=PANELS)
    args = p.parse_args()
    (freeze if args.step == 'freeze' else score)(args.panel)
