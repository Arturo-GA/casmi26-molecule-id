"""Twelve label-free pretraining queries exercise downstream interfaces before the long base."""
import csv,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
pa.set_cpu_count(1)
payload=Path(sys.argv[1]);work=Path(sys.argv[2]);work.mkdir(parents=True,exist_ok=True);inp=work/'input';inp.mkdir();start=time.monotonic()
pools=json.loads((payload/'r22/pretrain_pools.json').read_text());chosen=[mid for mid,ss in pools.items() if ss][:12]
frame=pq.read_table(payload/'r22/pretrain_queries.parquet',use_threads=False);frame=frame.filter(pc.is_in(frame['molecule_id'],value_set=pa.array(chosen)));pq.write_table(frame,inp/'queries.parquet')
(work/'r10_candidate_context.json').write_text('{}')
with (work/'r10_baseline_0479.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['molecule_id','smiles']);writer.writerows((mid,';'.join(pools[mid])) for mid in chosen)
commands=[
    [payload/'pack_inference.py',inp,work],
    [payload/'physical_gpu.py',work/'r10_features'],
    [payload/'r22_code/frozen_base.py',payload,work],
    [payload/'make_features.py','--queries',inp/'queries.parquet','--baseline',work/'pretrain_baseline.csv','--engine',payload/'engine','--work',work/'features'],
]
for args in commands:
    print('TRAINING PATH PREFLIGHT',str(args[0]),flush=True);subprocess.run([sys.executable,'-u',*map(str,args)],check=True,timeout=150)
with np.load(work/'features/bundle_features.npz') as a:assert np.isfinite(a['features']).all()
audit=json.loads((work/'frozen_r13_audit.json').read_text());assert audit['nonempty_queries']==12
result=dict(status='PASS',queries_with_inference=12,labels_read=False,training=False,seconds=time.monotonic()-start)
(work/'check.json').write_text(json.dumps(result,indent=2));print('TRAINING PATH PREFLIGHT PASS',json.dumps(result),flush=True)
