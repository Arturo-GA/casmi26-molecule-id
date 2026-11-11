"""Post-evaluation check that marker instability is not only grid assignment."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r24_isomer_information';OUT=HERE/'results';sys.path.insert(0,str(HERE))
from evaluate import formula_values,summary
def main():
    panels=json.loads((HERE/'panels.json').read_text());panels=[p for p in panels if p['ingest_lib']=='enveda-180' and p['arm']=='A_two_records']
    raw=pd.read_parquet(OLD/'spectra_selected.parquet',columns=['row_id','mz','it']).set_index('row_id');records=[]
    def contains(mass,masses,floor):return bool((np.abs(masses-mass)<=np.maximum(floor,5e-6*np.maximum(mass,masses))).any())
    for p in panels:
        for held in (0,1):
            ref=1-held
            for floor in (.002,.005,.010):
                for threshold in (.001,.01,.05):
                    n=retained=exclusive=0
                    for truth,rival in [(p['rows_a'],p['rows_b']),(p['rows_b'],p['rows_a'])]:
                        a=raw.loc[truth[ref]];b=raw.loc[rival[ref]];qa=raw.loc[truth[held]];qb=raw.loc[rival[held]]
                        for mass,intensity in zip(a.mz,a.it):
                            if intensity<threshold or contains(mass,b.mz,floor):continue
                            n+=1;hit=contains(mass,qa.mz,floor);retained+=int(hit);exclusive+=int(hit and not contains(mass,qb.mz,floor))
                    if n:
                        records.append(dict(formula=p['molecular_formula'],identity_pair='|'.join(sorted([p['key_a'],p['key_b']])),floor=floor,
                                      threshold=threshold,bins=n,retention=retained/n,reproducibility=exclusive/n))
    f=pd.DataFrame(records);out=[]
    for (floor,threshold),g in f.groupby(['floor','threshold']):
        out.append(dict(floor=float(floor),threshold=float(threshold),marker_occurrences=int(g.bins.sum()),
                        retention=summary(formula_values(g,'retention')),reproducibility=summary(formula_values(g,'reproducibility'))))
    report=dict(status='POSTHOC_REPRESENTATION_SENSITIVITY',results=out,
       note='Direct any-peak presence, without reference binning. Can count nearby masses repeatedly; upper/sensitivity check, not replacement of frozen primary or model selection.')
    (OUT/'presence_sensitivity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
