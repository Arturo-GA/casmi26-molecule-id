"""Encode anonymous spectra with the public MIST weights and an inferred formula."""
import argparse
from hashlib import sha256, file_digest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from formula_gate import HERE, PANELS, PROTON

sys.path[:0] = [str(HERE/'upstream_mist/src'), str(HERE/'site')]
import h5py
from mist.data.data import Spectra
from mist.data.featurizers import PeakFormula
from mist.data.input_signal import collate_spectrum_only
from mist.models.scaled_mist import ScaledMIST


MODELS = {'msg-noaug': 'mist_ranged.ckpt', 'msg-aug': 'mist_msg_aug.ckpt'}


def padded(features, idx):
    pad = 11 - len(features['form_vec'])
    return dict(form_vec=np.pad(features['form_vec'], ((0,pad),(0,0))),
                ion_vec=np.pad(features['ion_vec'], (0,pad)),
                intens=np.pad(features['frag_intens'], (0,pad)),
                peak_type=np.pad(features['peak_type'], (0,pad)),
                lengths=11-pad, instruments=features['instrument'], row_index=idx)


def make_features(scans, tmp):
    store = tmp/'spec_files.hdf5'
    with h5py.File(store, 'w') as handle:
        for r in scans.itertuples():
            peaks = [f'{m} {i}' for m,i in zip(r.ms2_mzs,r.ms2_normalized_intensities,strict=True)]
            handle.create_dataset(r.spectrum_id+'.ms', data='\n'.join([f'>parentmass {r.precursor_mz}',*peaks]))
    reader = PeakFormula(dataset_root=tmp, max_peaks=10, subformula_ppm=20., merge_collision_energies=True)
    rows, mids, observed = [], [], {}
    try:
        for r in scans.itertuples():
            name = str(r.instrument_type).lower()
            instrument = 'Orbitrap' if 'orbitrap' in name else 'QTOF' if 'tof' in name else 'Unknown'
            s = Spectra(spectra_name=r.spectrum_id, spectra_formula=r.formula, instrument=instrument, ionization=r.adduct)
            f = reader.featurize(s)
            observed[r.spectrum_id] = len(f['form_vec'])-1
            if len(f['form_vec']) > 1:
                rows.append(padded(f,len(rows)))
                mids.append(r.molecule_id)
    finally:
        if reader.spectrum_store._handle is not None:
            reader.spectrum_store._handle.close()
    return rows, mids, observed


def run(panel, formula_source, model_name):
    source = PANELS[panel]
    blind = source/'blind/casmi_blind_panel.parquet'
    panel_hash = sha256(blind.read_bytes()).hexdigest()
    if panel_hash != json.loads((source/'blind/blind_manifest.json').read_bytes())['sha256']:
        raise ValueError('Changed blind spectra')
    tag = 'sim' if formula_source == 'sim_consensus' else 'paired'
    form_path = HERE/'results'/f'{panel}_{tag}_predictions.csv'
    forms = pd.read_csv(form_path, keep_default_na=False).set_index('molecule_id')[formula_source]
    columns = ['molecule_id','spectrum_id','adduct','precursor_mz','instrument_type','ms2_mzs','ms2_normalized_intensities']
    scans = pd.read_parquet(blind,columns=columns)
    scans['formula'] = scans.molecule_id.map(forms)
    eligible = scans.adduct.eq('[M+H]+') & scans.formula.fillna('').ne('')
    scans = scans[eligible & (scans.precursor_mz-PROTON).between(157,500)].copy()
    output = HERE/'fingerprints'
    if model_name != 'msg-noaug':
        output /= model_name
    if formula_source != 'sim_consensus':
        output /= formula_source
    output.mkdir(parents=True, exist_ok=True)
    entry = json.loads((HERE/'upstream_mist/src/mist/artifacts.json').read_bytes())['artifacts'][model_name]
    ckpt = HERE/'models'/MODELS[model_name]
    with ckpt.open('rb') as f:
        if file_digest(f,'sha256').hexdigest() != entry['sha256']:
            raise ValueError('Unexpected MIST checkpoint')
    if model_name != 'msg-noaug':
        qc = json.loads((HERE/'results'/f'{model_name}_official_input_qc.json').read_bytes())
        if qc['checkpoint_sha256'] != entry['sha256'] or any(d['thresholded_unique'] < 2 for d in qc['devices'].values()):
            raise ValueError('The checkpoint must produce different fingerprints on official controls')
    checkpoint = torch.load(ckpt,map_location='cpu',weights_only=True)
    model = ScaledMIST(**checkpoint['config']['model'])
    model.load_state_dict(checkpoint['ema_model'],strict=True)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    with TemporaryDirectory(dir=output) as temp:
        rows, mids, fragments = make_features(scans,Path(temp))
    probabilities = []
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            batch = collate_spectrum_only(rows[start:start+32])
            batch.pop('row_indices')
            p,_ = model({k:v.to(device) for k,v in batch.items()})
            probabilities.extend(p.float().cpu().numpy())
    data = pd.DataFrame(probabilities, index=mids, columns=range(4096)).groupby(level=0,sort=True).mean()
    out = output/f'{panel}.npz'
    values = dict(molecule_id=data.index.to_numpy(dtype=str), formula=forms.reindex(data.index).to_numpy(dtype=str),
                  probabilities=data.to_numpy(dtype=np.float32))
    if not np.isfinite(values['probabilities']).all() or np.any((values['probabilities']<0)|(values['probabilities']>1)):
        raise ValueError('Invalid predicted probabilities')
    if out.exists():
        with np.load(out,allow_pickle=False) as previous:
            for k,v in values.items():
                np.testing.assert_array_equal(previous[k],v)
    else:
        stage = out.with_suffix('.tmp.npz')
        np.savez_compressed(stage,**values)
        stage.replace(out)
    manifest = dict(panel=panel,panel_sha256=panel_hash,formula_source=formula_source,
                    input_formula_sha256=sha256(form_path.read_bytes()).hexdigest(),
                    checkpoint_sha256=entry['sha256'],checkpoint_url=entry['url'],
                    weights=entry['description'],device=device,
                    upstream_mist_commit='48e339be6535546c87ba4f6b81a0f787c2e4ac40',eligible_queries=scans.molecule_id.nunique(),
                    encoded_queries=len(data),eligible_scans=len(scans),encoded_scans=len(rows),
                    assigned_fragments=fragments,output_sha256=sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(panel,device,len(data),len(rows),manifest['output_sha256'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=PANELS)
    p.add_argument('--formula-source',choices=['sim_consensus','base_majority'],default='sim_consensus')
    p.add_argument('--checkpoint',choices=MODELS,default='msg-noaug')
    args = p.parse_args()
    run(args.panel,args.formula_source,args.checkpoint)
