"""Screen original MFSA spectra for exact and reprocessed copies before inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from extract import HERE, ROOT, digest, read, write
from audit_profiles import REF, REPO, TOL_PRECURSOR, similarity, sketch, vector

PREVIOUS={
    'rypar':ROOT/'exp03/panel/blind/casmi_blind_panel.parquet',
    'ciead':ROOT/'exp03/panel/ciead/blind/casmi_blind_panel.parquet',
    'myco':ROOT/'exp07/myco_panel/blind/casmi_blind_panel.parquet',
    'prior_mfsa':ROOT/'exp18/mfsa_panel/blind/casmi_blind_panel.parquet',
}
PANEL=HERE/'provisional/blind'
GNPS=HERE/'gnps_window.parquet'


def compare(x,a,y,b):
    matches=[]
    if len(x)==len(y):
        if sketch(x,a)==sketch(y,b):
            matches.append('quantized_exact')
        if np.allclose(x,y,atol=.001,rtol=0) and np.allclose(a,b,atol=.002,rtol=0):
            matches.append('numeric_full_copy')
    if min(len(x),len(y))>=8:
        lo=np.searchsorted(y,x-.003)
        hi=np.searchsorted(y,x+.003,side='right')
        if np.count_nonzero(lo!=hi)>=8:
            comp=similarity(x,a,y,b)
            fa,fb=comp['query_intensity_fraction'],comp['reference_intensity_fraction']
            if comp['matched_peaks']>=8 and comp['matched_intensity_cosine']>=.997 and min(fa,fb)>=.65 and max(fa,fb)>=.97:
                matches.append('likely_reprocessed_copy')
    return matches


def audit(file, fields, reference_query):
    q_mass=np.array([r[0] for r in reference_query])
    out, totals= [],Counter()
    parquet=pq.ParquetFile(file)
    mcol,xcol,ycol,idcol=fields
    for batch in range(parquet.num_row_groups):
        masses=parquet.read_row_group(batch,columns=[mcol])[mcol].to_numpy()
        a=np.searchsorted(q_mass,masses-TOL_PRECURSOR)
        b=np.searchsorted(q_mass,masses+TOL_PRECURSOR,side='right')
        chosen=np.flatnonzero(np.isfinite(masses)&(a<b))
        if not len(chosen):
            continue
        reference=parquet.read_row_group(batch,columns=list(dict.fromkeys(fields[1:]))).take(chosen).to_pylist()
        totals['window_rows']+=len(chosen)
        for index,row in zip(chosen,reference,strict=True):
            x,y=vector(row[xcol],row[ycol])
            if len(x)<3:
                continue
            totals['profiles_checked']+=1
            for _,q_id,spec_id,qx,qy in reference_query[a[index]:b[index]]:
                hits=compare(qx,qy,x,y)
                if hits:
                    out.append(dict(molecule_id=q_id,spectrum_id=spec_id,reference_id=str(row[idcol]),
                                    reference_row_group=batch,reference_row=int(index),matches=hits))
    return dict(path=str(file),sha256=digest(file),rows=parquet.metadata.num_rows,**totals,matches=out)


def internal_copies(reference_query):
    out=[]
    for i,(mass,mid,spec,x,y) in enumerate(reference_query):
        for other_mass,other,other_spec,ox,oy in reference_query[i+1:]:
            if other_mass-mass>TOL_PRECURSOR:
                break
            if mid==other:
                continue
            hits=compare(x,y,ox,oy)
            if hits:
                out.append(dict(molecule_id=mid,other_molecule_id=other,spectrum_id=spec,
                                other_spectrum_id=other_spec,matches=hits))
    return out


def run(include_gnps):
    path=PANEL/'casmi_blind_panel.parquet'
    sha=digest(path)
    if read(PANEL/'blind_manifest.json')['sha256']!=sha:
        raise ValueError('Provisional panel digest differs')
    queries=sorted((row.precursor_mz,row.molecule_id,row.spectrum_id,*vector(row.ms2_mzs,row.ms2_normalized_intensities))
                   for row in pd.read_parquet(path).itertuples(index=False))
    targets={
        'train': (REPO/'data/train.parquet',('precursor_mz','ms2_mzs','ms2_normalized_intensities','source_id')),
        'massbank':(REF/'spectra.parquet',('precursor_mz','mzs','intensities','spectrum_id')),
        'delta':(REF/'external_reference_spectra/external_delta.parquet',
                 ('precursor_mz','ms2_mzs','ms2_normalized_intensities','record_id')),
        **{name:(file,('precursor_mz','ms2_mzs','ms2_normalized_intensities','spectrum_id')) for name,file in PREVIOUS.items()},
    }
    reports={}
    stage=HERE/'copy_audit_local.json'
    if include_gnps:
        local=read(stage)
        manifest=read(HERE/'gnps_window_manifest.json')
        if local['panel_sha256']!=sha or manifest['subset_sha256']!=digest(GNPS):
            raise ValueError('Spectral audit input changed')
        reports.update(local['sources'])
        targets={'gnps_mounted':(GNPS,('precursor_mz','mz','intensity','source_id'))}
    for name,(file,columns) in targets.items():
        if name=='train' and columns[3] not in pq.read_schema(file).names:
            columns=(*columns[:3],'inchikey')
        reports[name]=audit(file,columns,queries)
        print(name,len(reports[name]['matches']),reports[name].get('window_rows',0),flush=True)
    internal=internal_copies(queries)
    suspect={x['molecule_id'] for result in reports.values() for x in result['matches']}
    for row in internal:
        suspect.update((row['molecule_id'],row['other_molecule_id']))
    result=dict(panel_sha256=sha,sources=reports,within_new_panel=internal,
                suspect_query_ids=sorted(suspect),gnps_profiles_audited=include_gnps,
                precursor_window_da=TOL_PRECURSOR,threshold_source='exp18/mfsa_panel/audit_profiles.py')
    write(HERE/'copy_audit.json' if include_gnps else stage,result)


def gnps():
    import fetch_gnps_window as ranges
    ranges.BLIND=PANEL
    ranges.HERE=HERE
    ranges.GNPS=GNPS
    ranges.main()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('local','gnps','final','local-final'))
    stage=p.parse_args().stage
    if stage=='gnps':
        gnps()
    elif stage=='local-final':
        result=read(HERE/'copy_audit_local.json')
        result['missing_reference_scope']='GNPS peaks unavailable for the complete provisional precursor window. GNPS structure metadata was included in identity audit.'
        write(HERE/'copy_audit.json',result)
    else:
        run(stage=='final')
