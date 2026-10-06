import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import pathlib,sys,json,time
import numpy as np
R=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'research/b416/external/ahmedberatozer__casmi26-v4b-models/code'))
import evidence
t=time.monotonic()
assert evidence.match(np.array([100.]),np.array([101.007276]),1.007276).tolist()==[True]
assert evidence.match(np.array([100.]),np.array([100.5]),1.007276).tolist()==[False]
assert evidence.evidence('CCO',[dict(mz=[10,20],it=[1,1],adduct='[M+H]+',prec=47)]) is None
p=R/'experiments/modification_localization_expanded/results'
catalog=json.loads((p/'catalog.json').read_text());pairs=json.loads((p/'pair_manifest.json').read_text());spectra=json.loads((p/'spectra.json').read_text())
records=[]
for row in pairs:
    s=spectra[str(row['query_row'])];inp=dict(mz=s['ms2_mzs'],it=s['ms2_normalized_intensities'],prec=s['precursor_mz'],adduct=row['adduct'])
    smi=catalog['queries'][row['query']]['smiles']
    value=evidence.evidence(smi,[inp])
    assert value is None or 0<=value<=1
    candidates=[smi,'CCO','COC','CCCO','CC(C)O']
    result,diag=evidence.rerank(candidates,[inp],1.)
    assert result==candidates and diag['reason']=='strong_library'
    result,diag=evidence.rerank(candidates,[inp],0.)
    assert sorted(result)==sorted(candidates)
    records.append(dict(query=row['query'],score=value))
result=dict(status='PASS',real_spectra=len(records),finite_scores=sum(r['score'] is not None for r in records),seconds=time.monotonic()-t,gpu=False,scope='Correctness/resource checks only; not evidence of improved MRR',records=records)
(pathlib.Path(__file__).parent/'evidence_checks.json').write_text(json.dumps(result,indent=2))
print({k:v for k,v in result.items() if k!='records'})
