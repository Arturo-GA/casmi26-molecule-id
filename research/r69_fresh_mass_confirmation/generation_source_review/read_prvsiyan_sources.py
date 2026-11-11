"""Read-only public source metadata/source; never download weights or arrays."""
import hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding='utf-8')
OUT=Path(__file__).resolve().parent
api=KaggleApi();api.authenticate()
def pack(obj):
    if hasattr(obj,'to_dict'):return obj.to_dict()
    return obj
def save(name,value):
    p=OUT/name;p.write_text(json.dumps(value,indent=2,default=str),encoding='utf-8')
    return dict(file=name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
records=[]
folder=OUT/'prvsiyan_ranker';folder.mkdir(exist_ok=True)
api.dataset_metadata('prvsiyan/casmi26-ranker-features',str(folder))
f=api.dataset_list_files('prvsiyan/casmi26-ranker-features',page_size=100)
records.append(save('prvsiyan_ranker_files.json',pack(f)))
all_kernels=[]
for page in range(1,4):
    rows=api.kernels_list(user='prvsiyan',page=page,page_size=50,sort_by='dateCreated')
    all_kernels.extend(pack(x) for x in rows)
    if len(rows)<50:break
records.append(save('prvsiyan_kernels.json',all_kernels))
save('PRVSIYAN_FETCH_MANIFEST.json',dict(utc=datetime.now(timezone.utc).isoformat(),records=records,network_reads_only=True))
print('files',[(getattr(x,'name',None),getattr(x,'total_bytes',None)) for x in getattr(f,'files',[])])
print('kernels',len(all_kernels))
for r in all_kernels:print(r.get('ref'),r.get('title'))
