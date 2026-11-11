"""Bounded, foreground R19 inference only; no training, uploads, or retries."""
from common import *
from datetime import datetime,timezone
import subprocess
torchpy=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')
assert torchpy.is_file();start=time.monotonic()
jobs=[(torchpy,'physical_gpu.py',[str(HERE/'original/r10_features')]),(torchpy,'infer.py',['original']),
      (Path(sys.executable),'pack.py',['expanded']),(torchpy,'physical_gpu.py',[str(HERE/'expanded/r10_features')]),(torchpy,'infer.py',['expanded'])]
assert not (HERE/'frozen_run.json').exists(),'No duplicate launches'
state=dict(status='RUNNING',pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),training=False,labels_read=False,completed=[])
save(HERE/'frozen_run.json',state)
for py,script,args in jobs:
    print('BEGIN',script,args,flush=True);tick=time.monotonic()
    state['current']=dict(script=script,args=args);save(HERE/'frozen_run.json',state)
    try:subprocess.run([str(py),str(HERE/script),*args],cwd=ROOT,check=True,timeout=1800)
    except Exception as exc:
        state.update(status='FAILED',error=str(exc));save(HERE/'frozen_run.json',state);raise
    state['completed'].append(dict(script=script,args=args,seconds=time.monotonic()-tick));save(HERE/'frozen_run.json',state)
state.update(status='COMPLETE',seconds=time.monotonic()-start,utc_completed=datetime.now(timezone.utc).isoformat());state.pop('current',None);save(HERE/'frozen_run.json',state)
print('R20 FROZEN INFERENCE COMPLETE',round(state['seconds'],1),'seconds',flush=True)
