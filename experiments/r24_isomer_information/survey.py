"""Metadata-only feasibility census; does not compare spectra or read reserved labels."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
start=time.monotonic()
columns=['ingest_lib','normalized_smiles','molecular_formula','instrument_type','adduct','ionization_mode',
         'precursor_mz','precursor_error_ppm','num_peaks','collision_energy_ev','collision_energy_orig_units']
table=ds.dataset(ROOT/'data/train.parquet').to_table(columns=columns,use_threads=False)
frame=table.to_pandas();del table
frame['row_id']=np.arange(len(frame),dtype=np.int64)
keys=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet').to_pandas()
lookup=dict(zip(keys.normalized_smiles,keys.metric_key))
frame['metric_key']=frame.normalized_smiles.map(lookup)
def single(x):
    if x is None or len(x)!=1:return np.nan
    v=float(x[0]);return v if np.isfinite(v) and 0<v<=200 else np.nan
frame['ce']=frame.collision_energy_ev.map(single)
frame['ce_key']=frame.ce.round(6)
sources=[]
for source,group in frame.groupby('ingest_lib'):
    single_valid=(group.ce.notna() & (group.collision_energy_orig_units=='eV'))
    sources.append(dict(source=source,rows=len(group),metric_identities=group.metric_key.nunique(),single_eV_rows=int(single_valid.sum()),
                        multi_energy_rows=int(group.collision_energy_ev.map(lambda x:x is not None and len(x)>1).sum())))
good=(frame.metric_key.notna() & frame.ce.notna() & (frame.collision_energy_orig_units=='eV') &
      frame.precursor_error_ppm.abs().le(10) & frame.num_peaks.ge(5) & frame.instrument_type.notna() &
      frame.adduct.isin(['[M+H]+','[M-H]-','[M+Na]+']))
selected=frame.loc[good].drop(columns=['collision_energy_ev']).copy()
condition=['ingest_lib','instrument_type','adduct','ce_key','molecular_formula']
summary=[]
for source,g in selected.groupby('ingest_lib'):
    count=g.groupby(condition+['normalized_smiles','metric_key'],dropna=False).size().rename('n').reset_index()
    eligible=count[count.n>=2]
    pools=count.groupby(condition).metric_key.nunique()
    pools2=eligible.groupby(condition).metric_key.nunique()
    summary.append(dict(source=source,rows=len(g),identities=g.metric_key.nunique(),conditions=len(pools),
                        same_structure_repeat_conditions=len(eligible),repeat_identities=eligible.metric_key.nunique(),
                        conditions_with_isomers=int((pools>=2).sum()),conditions_with_two_repeated_isomers=int((pools2>=2).sum()),
                        repeat_rows=int(eligible.n.sum()),instruments=g.instrument_type.value_counts().head(6).to_dict(),
                        energies=g.ce_key.value_counts().head(12).to_dict(),adducts=g.adduct.value_counts().to_dict()))
selected.to_parquet(HERE/'metadata_eligible.parquet',index=False)
report=dict(status='METADATA_ONLY_FEASIBILITY',created_utc=datetime.now(timezone.utc).isoformat(),rows_total=len(frame),
            sources=sources,eligible_by_source=summary,conditions=condition,
            source_path='data/train.parquet',source_bytes=(ROOT/'data/train.parquet').stat().st_size,
            metadata_rows_saved=len(selected),spectral_similarities_computed=False,seconds=time.monotonic()-start)
(OUT/'survey.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
