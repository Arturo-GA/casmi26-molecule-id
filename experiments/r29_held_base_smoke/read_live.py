"""One bounded read-only log snapshot; never launches, retries, trains or submits."""
import os,json,time,threading,queue
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
HERE=Path(__file__).resolve().parent;KERNEL='jarturo/casmi26-r29-held-base-r28-smoke-gpu'
events=queue.Queue();api=KaggleApi();api.authenticate()
def reader():
    try:
        for e in api.kernels_logs_stream(KERNEL):events.put(e)
    except Exception as e:events.put({'reader_error':type(e).__name__})
    finally:events.put(None)
threading.Thread(target=reader,daemon=True).start();stop=time.monotonic()+25;seen=[]
while time.monotonic()<stop:
    try:event=events.get(timeout=min(1,max(.01,stop-time.monotonic())))
    except queue.Empty:continue
    if event is None:break
    seen.append(event)
    line=str(event.get('data',event.get('reader_error','')))
    if 'R29' in line or 'Traceback' in line or 'Error' in line:print(line[:2000],flush=True)
path=HERE/'checks/live_stream.jsonl'
with path.open('a',encoding='utf-8') as f:
    for e in seen:f.write(json.dumps(e,ensure_ascii=False)+'\n')
print(json.dumps(dict(events=len(seen),preflight_complete=any('R29 STAGE COMPLETE 00_preflight' in str(e.get('data','')) for e in seen),read_only=True)),flush=True)
