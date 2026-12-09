"""Remove every fragment token but keep the actual precursor formula, instrument and adduct."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'exp03'),str(ROOT/'exp11')]
from encode import make_features, ScaledMIST, collate_spectrum_only
from evaluate_rescues import key, evaluate, summarize
from formula_gate import BASE, PANELS, PROTON, formula
from rank_mist import active_bits


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=PANELS)
    name = p.parse_args().panel
    out = HERE/name
    prior = json.loads((out/'freeze.json').read_bytes())
    window = out/'window.parquet'
    if digest(window)!=prior['window']:
        raise ValueError('Unverified virtual ranking')
    previous = pd.read_parquet(window).query("arm=='real'")
    original = ROOT/'exp11/fingerprints/msg-aug/base_majority'/f'{name}.npz'
    with np.load(original,allow_pickle=False) as f:
        forms = dict(zip(f['molecule_id'],f['formula'],strict=True))
        real = dict(zip(f['molecule_id'],f['probabilities'],strict=True))
    blind = PANELS[name]/'blind/casmi_blind_panel.parquet'
    if digest(original)!=prior[str(original.relative_to(ROOT))] or digest(blind)!=prior[str(blind.relative_to(ROOT))]:
        raise ValueError('Changed fingerprints or spectra')
    scans = pd.read_parquet(blind)
    scans['formula'] = scans.molecule_id.map(forms)
    scans = scans[scans.formula.notna() & scans.adduct.eq('[M+H]+') & (scans.precursor_mz-PROTON).between(157,500)]
    with TemporaryDirectory(dir=out) as temp:
        rows,mids,_ = make_features(scans,Path(temp))
    ckpt = ROOT/'exp11/models/mist_msg_aug.ckpt'
    if digest(ckpt)!='9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177':
        raise ValueError('Unverified checkpoint')
    checkpoint = torch.load(ckpt,map_location='cpu',weights_only=True)
    model = ScaledMIST(**checkpoint['config']['model'])
    model.load_state_dict(checkpoint['ema_model'],strict=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    torch.set_num_threads(4)
    arms = {}
    for arm in ['real','precursor']:
        predictions = []
        with torch.inference_mode():
            for start in range(0,len(rows),32):
                chunk = rows[start:start+32]
                if arm == 'precursor':
                    clones = []
                    for row in chunk:
                        last = row['lengths']-1
                        if row['peak_type'][last] != 3:
                            raise ValueError('Missing precursor')
                        clone = {**row,'lengths':1}
                        for k in ('form_vec','ion_vec','intens','peak_type'):
                            clone[k] = np.zeros_like(row[k])
                            clone[k][0] = row[k][last]
                        clones.append(clone)
                    chunk = clones
                b = collate_spectrum_only(chunk)
                b.pop('row_indices')
                v,_ = model({k:t.to(device) for k,t in b.items()})
                predictions.extend(v.cpu().numpy())
        df = pd.DataFrame(predictions,index=mids).groupby(level=0,sort=True).mean()
        arms[arm] = dict(zip(df.index,df.to_numpy(),strict=True))
    if set(real)!=set(arms['real']):
        raise ValueError('Published and reproduced input coverage differ')
    for mid, values in real.items():
        np.testing.assert_allclose(values,arms['real'][mid],rtol=1e-5,atol=1e-6)
    base = pd.read_csv(BASE[name]/'replay_ranked.csv',dtype=str,keep_default_na=False)
    vt = json.loads((BASE[name]/'vt_lists.json').read_bytes())
    predictions, ranks = [], []
    for mid,ss in base.itertuples(index=False):
        if mid not in forms or mid not in vt:
            continue
        incumbent = {key(s.strip()) for s in ss.split(';') if s.strip()}
        scores = {}
        prob = arms['precursor'][mid]
        prob = prob / np.linalg.norm(prob)
        for s in [*ss.split(';'),*vt[mid]['smiles']]:
            s = s.strip()
            if not s or formula(s)[0]!=forms[mid]:
                continue
            k,bits = key(s),active_bits(s)
            if not k or not len(bits):
                continue
            z = float(prob[bits].sum()/np.sqrt(len(bits)))
            if k not in scores or (z,s)>scores[k]:
                scores[k] = (z,s)
        real_keys = set(previous.loc[previous.molecule_id.eq(mid),'key'])
        if set(scores)!=real_keys:
            raise ValueError('Candidate sets must match')
        order = sorted(scores,key=lambda k:(-scores[k][0],k))
        ranks.extend((mid,k,scores[k][0]) for k in order)
        if len(order)>1 and scores[order[0]][0]>scores[order[1]][0] and order[0] not in incumbent and incumbent&scores.keys():
            predictions.append((mid,'precursor',1,scores[order[0]][1]))
    props = pd.DataFrame(predictions,columns=['molecule_id','arm','rank','smiles'])
    props.to_csv(out/'precursor_proposals.csv',index=False)
    values = pd.DataFrame(ranks,columns=['molecule_id','key','score'])
    values['rank'] = values.groupby('molecule_id').score.rank(method='max',ascending=False)
    values.to_parquet(out/'precursor_window.parquet',index=False)
    labels = pd.read_json(PANELS[name]/'labels.json')
    paired = evaluate(labels,base,props,['precursor'])
    exact = values[values.key.eq(values.molecule_id.map(labels.set_index('molecule_id').truth_metric_key))]
    result = dict(activations=len(props),eligibility=len(forms),
                  true_ranks={mid:int(r) for mid,r in exact[['molecule_id','rank']].itertuples(index=False)},
                  policies={rule:summarize(g) for rule,g in paired.groupby('rule')})
    (out/'precursor_control.json').write_text(json.dumps(result,indent=2))
    print(name,len(props),result['policies']['fifth'],flush=True)


if __name__=='__main__':
    main()
