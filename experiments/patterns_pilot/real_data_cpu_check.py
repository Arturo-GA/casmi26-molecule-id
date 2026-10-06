"""Run the actual pilot end to end on a bounded sample of official training rows."""
import os
import subprocess
import sys
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

root=Path(__file__).resolve().parents[2]
out=root/'experiments/patterns_pilot/cpu_real_check'
out.mkdir(exist_ok=True)
source=root/'data/train.parquet'
pf=pq.ParquetFile(source)
batch=next(pf.iter_batches(batch_size=2048))
sample=out/'sample_train.parquet'
pq.write_table(pa.Table.from_batches([batch]),sample)
env=os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES='',CASMI_CPU_SMOKE='1',CASMI_TRAIN_PATH=str(sample),
           CASMI_OUTPUT=str(out),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with (out/'execution.log').open('w',encoding='utf-8') as log:
    result=subprocess.run([sys.executable,str(Path(__file__).with_name('pilot.py'))],env=env,
                          stdout=log,stderr=subprocess.STDOUT,timeout=300)
if result.returncode:
    print((out/'execution.log').read_text(encoding='utf-8')[-6000:])
    raise SystemExit(result.returncode)
print((out/'status.json').read_text())
print('Actual pipeline completed on 2048 official training rows in CPU-only mode. Not scientific performance evidence.')
