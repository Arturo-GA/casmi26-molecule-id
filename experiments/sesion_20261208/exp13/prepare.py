"""Build blinded same-instrument, single-energy replicates for the frozen cohorts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'exp03/panel'))
from build import collect, metric_key, read_rypar, REPO

ADDUCT = '[M+H]+'


def rypar(same_method=False):
    panel = ROOT/'exp03/panel'
    labels = pd.read_json(panel/'labels.json')
    archived = pd.read_parquet(panel/'blind/casmi_blind_panel.parquet')
    instruments = archived[archived.adduct.eq(ADDUCT)].set_index('molecule_id').instrument_type.to_dict()
    observations, _, _ = collect(['rypar'])
    methods = {}
    original_method = {}
    if same_method:
        methods = {m['FEATURE_ID']:m.get('FRAGMENTATION_METHOD') for m,_,_ in read_rypar(panel/'raw/rypar.mgf')}
        for r in labels.itertuples():
            for s in r.records:
                if s['adduct']==ADDUCT:
                    original_method[r.molecule_id] = methods[s['source_id']]
    rows = []
    for mid, key in labels[['molecule_id','truth_metric_key']].itertuples(index=False):
        for _, scan, meta, _ in sorted(observations[key],key=lambda obs:obs[1]['source_id']):
            if scan['adduct'] != ADDUCT or meta['instrument'] != instruments.get(mid):
                continue
            if same_method and (not original_method.get(mid) or methods[scan['source_id']] != original_method[mid]):
                continue
            energy = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)\s*eV(?:\s*\(absolute\))?',str(meta['collision_energy']),flags=re.I)
            if energy:
                rows.append((mid,float(energy.group(1)),scan['precursor'],scan['mz'],scan['intensity']))
    return rows, labels[['molecule_id','truth_metric_key']]


def enveda():
    cols = ['inchikey14','normalized_smiles','adduct','precursor_mz','collision_energy_ev',
            'instrument_type','ms2_mzs','ms2_normalized_intensities']
    data = pq.read_table(REPO/'data/train.parquet',filters=[('ingest_lib','=','enveda-np-examples')],columns=cols).to_pandas()
    ids = {k:'EV_'+sha256(('energy-v1|'+k).encode()).hexdigest()[:20] for k in data.inchikey14.unique()}
    labels = data[['inchikey14','normalized_smiles']].drop_duplicates().copy()
    labels['molecule_id'] = labels.inchikey14.map(ids)
    labels['truth_metric_key'] = labels.normalized_smiles.map(metric_key)
    labels = labels[['molecule_id','truth_metric_key']].drop_duplicates()
    if labels.molecule_id.duplicated().any() or labels.truth_metric_key.isna().any():
        raise ValueError('Ambiguous organizer identity')
    rows = []
    for r in data[data.adduct.eq(ADDUCT)].itertuples():
        ce = r.collision_energy_ev
        if ce is None or len(ce) != 1 or 'timstof' not in str(r.instrument_type).lower():
            continue
        rows.append((ids[r.inchikey14],float(ce[0]),r.precursor_mz,r.ms2_mzs,r.ms2_normalized_intensities))
    return rows, labels


def save(name, rows, labels):
    data = []
    used = set()
    for mid, energy, precursor, mz, intensity in rows:
        if not 10 <= energy <= 80 or (mid,energy) in used:
            continue
        mz, intensity = np.asarray(mz,dtype=float), np.asarray(intensity,dtype=float)
        ok = np.isfinite(mz) & np.isfinite(intensity) & (mz>0) & (intensity>0)
        if not np.isfinite(precursor) or not np.any(ok & (mz < precursor-1.5)):
            continue
        mz, intensity = mz[ok], intensity[ok]
        used.add((mid,energy))
        data.append(dict(molecule_id=mid,adduct=ADDUCT,energy=energy,precursor_mz=precursor,
                         ms2_mzs=mz,ms2_normalized_intensities=intensity/intensity.max()))
    counts = Counter(r['molecule_id'] for r in data)
    both = pd.DataFrame(r for r in data if counts[r['molecule_id']] >= 2).sort_values(['molecule_id','energy'])
    folder = HERE/name
    folder.mkdir(exist_ok=True)
    blind = folder/'blind.parquet'
    destination = folder/'labels.csv'
    if not blind.exists():
        both.to_parquet(blind,index=False)
    else:
        pd.testing.assert_frame_equal(pd.read_parquet(blind),both.reset_index(drop=True))
    labels.sort_values('molecule_id').to_csv(destination,index=False)
    report = dict(queries_all=len(labels),queries_one_or_more=len(counts),eligible=both.molecule_id.nunique(),
                  eligible_scans=len(both),energy_counts=both.energy.value_counts().sort_index().to_dict(),
                  query_sha256=sha256(blind.read_bytes()).hexdigest(),labels_sha256=sha256(destination.read_bytes()).hexdigest(),
                  canonical_distinct=labels.truth_metric_key.nunique())
    (folder/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(name,json.dumps(report),flush=True)


if __name__ == '__main__':
    if '--same-method' in sys.argv:
        save('rypar_same_method',*rypar(same_method=True))
    else:
        save('rypar',*rypar())
        save('enveda',*enveda())
