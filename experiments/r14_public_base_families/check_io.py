"""Actual competition schema plus controlled ranking/fallback cases; not a score test."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];work=HERE/'checks/io';work.mkdir(parents=True,exist_ok=True)
frame=pd.read_parquet(ROOT/'data/test.parquet');ids=sorted(frame.molecule_id.unique())[:4]
frame=frame[frame.molecule_id.isin(ids)].copy()
frame.loc[frame.molecule_id==ids[-1],'adduct']='[M+2H]2+'
frame.to_parquet(work/'queries.parquet',index=False)
molecules=json.loads((ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json').read_text())
candidates=[r['smiles'] for r in molecules[:25]];candidates[3]='C'
assert len(set(candidates))==25
base=pd.DataFrame({'molecule_id':ids,'smiles':[';'.join(candidates)]*4});base.to_csv(work/'baseline.csv',index=False)
subprocess.run([sys.executable,str(HERE/'upload/pack.py'),'--queries',str(work/'queries.parquet'),'--baseline',str(work/'baseline.csv'),'--out',str(work)],check=True)
with np.load(work/'inference_arrays.npz') as z:
    a={k:z[k] for k in z.files}
assert not a['supported'][a['cids'][3]] and not a['view_valid'][-1].any()
assert a['view_valid'][:-1].any(1).all()
score=np.tile(np.arange(25,dtype=np.float32),4)
np.savez_compressed(work/'family_scores.npz',scores=np.stack([score]*3),offsets=a['offsets'],supported=a['supported'][a['cids']],query_supported=a['view_valid'].any(1))
pd.DataFrame({'molecule_id':ids+['unused'],'library_max':[.95,.2,.5,.2,float('nan')]}).to_parquet(work/'library.parquet',index=False)
subprocess.run([sys.executable,str(HERE/'upload/finalize.py'),'--work',str(work),'--baseline',str(work/'baseline.csv'),'--library',str(work/'library.parquet'),'--output',str(work/'submission.csv')],check=True)
result=pd.read_csv(work/'submission.csv',dtype=str);audit=json.loads((work/'integration_audit.json').read_text())
assert result.iloc[0].smiles==base.iloc[0].smiles and result.iloc[-1].smiles==base.iloc[-1].smiles
assert audit['changed_rows']==2 and audit['top1_changed']==0
assert all(s.split(';')[3]=='C' for s in result.smiles)
report=dict(status='PASS',actual_competition_schema=True,reference_protected=True,unsupported_query_protected=True,
    unsupported_candidate_slot_protected=True,unprocessed_nan_diagnostics_ignored=True,nontrivial_changes=2,
    string_ids_preserved=result.molecule_id.tolist()==ids,not_a_benchmark=True)
(HERE/'checks/io_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
