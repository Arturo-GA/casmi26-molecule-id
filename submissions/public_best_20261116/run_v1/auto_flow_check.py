"""One status request; bounded existing-log read only while running."""
import collections
import datetime as dt
import json
from pathlib import Path
import threading
import time
from kaggle.api.kaggle_api_extended import KaggleApi

HERE = Path(__file__).resolve().parent
STATUS = HERE.parent / 'RUN_STATUS.json'
KERNEL = 'jarturo/casmi26-public-0-492-base-full-visible-audit'
api = KaggleApi(); api.authenticate()
response = api.kernels_status(KERNEL)
rec = dict(checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),kernel=KERNEL,
    expected_kernel_version=1,status=str(response.status),failure_message=response.failure_message or '',
    status_requests=1,new_execution=False,competition_submission=False)
events = collections.deque(maxlen=30); errors=[]
if 'RUNNING' in rec['status']:
    def read_stream():
        try:
            for item in api.kernels_logs_stream(KERNEL): events.append(item)
        except Exception as e: errors.append(type(e).__name__)
    started=time.monotonic(); t=threading.Thread(target=read_stream,daemon=True);t.start();t.join(52)
    rec.update(stream_budget_seconds=52,stream_elapsed_seconds=round(time.monotonic()-started,3),
        stream_finished=not t.is_alive(),stream_errors=errors,tail_events=len(events))
    tail=list(events)
    (HERE/'auto_flow_stream_tail.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=True)+'\n' for e in tail),encoding='utf-8')
    lines=''.join(str(e.get('data','')) for e in tail)
    (HERE/'auto_flow_stream_tail.txt').write_text(lines,encoding='utf-8')
    rec['latest_event_time']=tail[-1].get('time') if tail else None
    rec['latest_log_tail']=lines[-1800:]
else:
    files=[];token=None
    while True:
        result=api.kernels_list_files(KERNEL,page_token=token,page_size=100)
        for f in result.files or []:
            files.append(dict(name=getattr(f,'name',getattr(f,'file_name',None)),
                              bytes=getattr(f,'total_bytes',getattr(f,'size',None))))
        token=result.next_page_token
        if not token:break
    (HERE/'auto_flow_output_inventory.json').write_text(json.dumps(files,indent=2)+'\n',encoding='utf-8')
    rec['output_file_count']=len(files)
(HERE/'auto_flow_status.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf-8')
state=json.loads(STATUS.read_text());state.update(status=rec['status'],checked_utc=rec['checked_utc'],
    failure_message=rec['failure_message'],latest_status_evidence='run_v1/auto_flow_status.json')
if events:
    state.update(latest_stream_tail='run_v1/auto_flow_stream_tail.txt',latest_progress_evidence='run_v1/auto_flow_status.json',
        latest_stream_check_utc=rec['checked_utc'],observed_progress_elapsed_seconds=rec['latest_event_time'])
STATUS.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
print(json.dumps(rec,ensure_ascii=True),flush=True)
