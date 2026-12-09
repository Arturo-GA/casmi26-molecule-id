"""Compare deposited precursor errors and MS/MS density with the organizer's NP examples."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from formula_gate import HERE, PANELS, PROTON, formula


def describe(frame):
    r = frame[frame.adduct.eq('[M+H]+')].copy()
    r['mass'] = r.smiles.map(lambda s: formula(s)[1])
    r = r[r.mass.gt(0) & r.precursor_mz.gt(0)].copy()
    r['signed_ppm'] = 1.e6 * (r.precursor_mz - (r.mass + PROTON)) / (r.mass + PROTON)
    r['abs_ppm'] = r.signed_ppm.abs()
    mol = r.groupby('molecule_id').agg(median_abs_ppm=('abs_ppm','median'),peak_count=('peaks','median'))
    error = mol.median_abs_ppm
    return dict(all_queries=frame.molecule_id.nunique(),eligible_queries=len(mol),eligible_spectra=len(r),
                median_abs_ppm=float(error.median()),p90_abs_ppm=float(error.quantile(.90)),
                within_0_1ppm=int(error.le(.1).sum()),within_1ppm=int(error.le(1).sum()),
                within_10ppm=int(error.le(10).sum()),median_peak_count=float(mol.peak_count.median()))


def main():
    repo = Path(r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id')
    rows = pq.read_table(repo/'data/train.parquet',filters=[('ingest_lib','=','enveda-np-examples')],
        columns=['inchikey14','normalized_smiles','adduct','precursor_mz','num_peaks']).to_pandas()
    rows = rows.rename(columns={'inchikey14':'molecule_id','normalized_smiles':'smiles','num_peaks':'peaks'})
    report = {'enveda_np_examples':describe(rows)}
    for name,path in PANELS.items():
        spectra = pd.read_parquet(path/'blind/casmi_blind_panel.parquet',
            columns=['molecule_id','precursor_mz','adduct','ms2_mzs'])
        spectra['peaks'] = spectra.ms2_mzs.map(len)
        labels = pd.read_json(path/'labels.json')[['molecule_id','smiles']]
        report[name] = describe(spectra.merge(labels,on='molecule_id',validate='many_to_one'))
    (HERE/'results/precursor_transfer.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
