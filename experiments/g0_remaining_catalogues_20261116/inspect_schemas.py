"""Inspect only column names/types and safe metadata shapes, without targets."""
import gc
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.resource_limits();start=time.process_time()
import pyarrow as pa
import pyarrow.parquet as pq
from safe_metadata import read_restricted
pa.set_cpu_count(1);pa.set_io_thread_count(1)
selection=json.loads((HERE/'selection_manifest.json').read_text())['files'];schemas=[]
for s in selection:
 path=HERE/'data'/s['label']/s['file_name']
 if path.suffix=='.parquet':
  f=pq.ParquetFile(path);info=dict(kind='parquet',rows=f.metadata.num_rows,
    fields=[dict(name=field.name,type=str(field.type)) for field in f.schema_arrow])
 elif path.suffix=='.pkl':
  obj,counts=read_restricted(path)
  info=dict(kind='restricted_pickle',fields={k:dict(type=type(v).__name__,length=len(v) if hasattr(v,'__len__') else None,
    dtype=str(getattr(v,'dtype',''))) for k,v in obj.items()},opcode_counts=counts)
  del obj;gc.collect()
 else:continue
 info.update(label=s['label'],file_name=s['file_name']);schemas.append(info)
 print(json.dumps({k:v for k,v in info.items() if k!='opcode_counts'}),flush=True)
 assert time.process_time()-start<600;limits.memory()
(HERE/'schemas.json').write_text(json.dumps(schemas,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(cpu_seconds=time.process_time()-start,memory=limits.memory())),flush=True)
