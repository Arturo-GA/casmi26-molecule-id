"""Replace the original Rypar protonated view with separate 40- and 60-eV acquisitions."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'exp03/panel'))
from build import ADDUCTS, collect, read_rypar


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    folder = ROOT/'exp03/panel'
    original = folder/'blind/casmi_blind_panel.parquet'
    assert digest(original)==json.loads((folder/'blind/blind_manifest.json').read_bytes())['sha256']
    table = pq.read_table(original)
    labels = pd.read_json(folder/'labels.json')
    src = {r['spectrum_id']:(k,r['source_id']) for k,records in labels[['truth_metric_key','records']].itertuples(index=False)
           for r in records}
    methods = {m['FEATURE_ID']:m['FRAGMENTATION_METHOD'] for m,_,_ in read_rypar(folder/'raw/rypar.mgf')}
    data,_,_ = collect(['rypar'])
    for energy in (40,60):
        rows = table.to_pylist()
        swaps = {}
        for r in rows:
            if r['adduct']!='[M+H]+':
                continue
            key, old_id = src[r['spectrum_id']]
            options = [a for _,a,m,_ in data[key] if a['adduct']==r['adduct'] and m['instrument']==r['instrument_type']
                       and methods[a['source_id']]==methods[old_id] and m['collision_energy']==f'{energy} eV (absolute)']
            choice = min(options,key=lambda s:s['source_id'])
            if choice['source_id']==old_id:
                raise ValueError('Acquisition was already used in the baseline')
            peak = np.array(choice['intensity'],dtype=float)
            r.update(ms2_mzs=choice['mz'],ms2_normalized_intensities=(peak/peak.max()).tolist(),base_peak_intensity=float(peak.max()),
                     precursor_mz=choice['precursor'],collision_energy_orig=f'{energy} eV (absolute)',
                     collision_energy_ev=[float(energy)],collision_energy_orig_units='eV')
            swaps[r['spectrum_id']] = [old_id,choice['source_id']]
        out = HERE/'energies'/str(energy)
        out.mkdir(parents=True,exist_ok=True)
        blind = out/'queries.parquet'
        pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),blind,compression='zstd')
        receipt = dict(energy=energy,replaced=len(swaps),unchanged=len(rows)-len(swaps),whole_queries=labels.molecule_id.nunique(),
                       blind_sha256=digest(blind),original_sha256=digest(original),sources=swaps)
        (out/'manifest.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        print(energy,len(swaps),receipt['blind_sha256'],flush=True)


if __name__ == '__main__':
    main()
