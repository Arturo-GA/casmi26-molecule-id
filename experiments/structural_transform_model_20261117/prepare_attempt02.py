"""Resource/reporting-only repair; preserves the initial frozen scientific code."""
from pathlib import Path
import hashlib,json,math,shutil
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'attempt02';DATA=HERE/'data'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def save(p,o):Path(p).write_text(json.dumps(o,indent=2)+'\n',encoding='utf-8')
def main():
    assert not OUT.exists();OUT.mkdir();(OUT/'data').mkdir()
    old=json.loads((HERE/'TRAIN_FREEZE.json').read_text());probe=json.loads((HERE/'GPU_MEMORY_PROBE.json').read_text());assert probe['status']=='PASS'
    for name,key in [('train.py','trainer_sha256'),('evaluate.py','evaluator_sha256'),('model.py','model_sha256'),('common.py','common_sha256'),('MODEL_PROTOCOL.txt','protocol_sha256')]:assert sha(HERE/name)==old[key]
    assert not any(DATA.glob('*_weights.pt')) and not (HERE/'GPU_RUNTIME_PREFLIGHT.json').exists()
    archive=OUT/'data/attempt01';archive.mkdir()
    for p in [HERE/'TRAIN_FREEZE.json',HERE/'train.py',HERE/'evaluate.py',DATA/'gpu_stdout.log',DATA/'gpu_stderr.log']:shutil.copy2(p,archive/p.name)
    q=np.load(DATA/'view_q.npy',allow_pickle=False);r=np.load(DATA/'view_r.npy',allow_pickle=False);needed=len(np.unique(np.concatenate((q,r))))
    pre=json.loads((HERE/'PREFLIGHT_SUMMARY.json').read_text())
    cache_bytes=needed*(96*64+128)*4
    inputs_bytes=2*108389836;metadata_bytes=pre['bank']['estimated_metadata_bytes'];score_buffers=256*1024**2
    future=max(1024**3,cache_bytes+inputs_bytes+metadata_bytes+score_buffers)
    estimated=probe['observed_peak_private_commit_bytes']+future
    cap=math.ceil(estimated*1.25/1024**3)*1024**3;assert cap<=8*1024**3
    repair={'status':'PREPARED_NO_RETRY_YET','scientific_change':False,'model_protocol_sha256':sha(HERE/'MODEL_PROTOCOL.txt'),'original_train_freeze_sha256':sha(HERE/'TRAIN_FREEZE.json'),
            'first_error':'MemoryError under host commit2GiB; first exception masked by finalizer4MiB allocation','first_runtime_preflight_completed':False,'first_fit_steps':0,
            'first_gpu_wall_upper_seconds':21,'wall_bound_basis':'stdout creation17:53:52.2371336Z through final stderr17:54:11.7210645Z, rounded upward plus margin',
            'probe_sha256':sha(HERE/'GPU_MEMORY_PROBE.json'),'prior_gpu_wall_upper_seconds':probe['cumulative_gpu_wall_upper_seconds'],
            'required_encoded_heldout_views':needed,'encoded_cache_bytes':cache_bytes,'additional_inputs_bytes':inputs_bytes,'bank_metadata_bytes':metadata_bytes,'score_buffers_bytes':score_buffers,
            'future_memory_allowance_bytes':future,'observed_probe_commit_bytes':probe['observed_peak_private_commit_bytes'],'host_commit_cap_bytes':cap,
            'cap_rule':'ceil_GiB(1.25*(observed synthetic peak commit + max(1GiB, inputs+bank+encoded_cache+scoring buffers)))',
            'physical_available_required_bytes':12*1024**3,'total_gpu_wall_cap_seconds':1800,'originals_preserved':True,
            'changes':['host memory control only','39s prior GPU allowance retained','64KiB SHA streaming','1MiB emergency error-report reserve','attempt02 receipts; no original overwrite']}
    save(OUT/'TECHNICAL_AMENDMENT.json',repair)
    source=(HERE/'train.py').read_text()
    addition='''\n# Technical resource repair; original common/model/protocol remain byte-identical.\nimport ctypes,json,traceback\nimport common as _common\nRUN=Path(__file__).resolve().parent\nREPAIR=read(RUN/'TECHNICAL_AMENDMENT.json')\nPRIOR_GPU=float(REPAIR['prior_gpu_wall_upper_seconds'])\n_LIMITS=limits_module()\ndef sha(path):\n    h=hashlib.sha256()\n    with Path(path).open('rb') as f:\n        for block in iter(lambda:f.read(65536),b''):h.update(block)\n    return h.hexdigest()\n_common.sha=sha\ndef limits_module():return _LIMITS\ndef controls():\n    class Mem(ctypes.Structure):\n        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended')]\n    m=Mem();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))\n    assert m.avail_phys>=REPAIR['physical_available_required_bytes']\n    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t];assert k.SetProcessAffinityMask(k.GetCurrentProcess(),2)\n    _LIMITS.MEMORY_LIMIT=REPAIR['host_commit_cap_bytes'];return _LIMITS.resource_limits()\n'''
    source=source.replace('from model import RelationModel','from model import RelationModel\n'+addition)
    source=source.replace('import argparse,gc,hashlib,threading','import argparse,gc,hashlib,threading,sys\nsys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))')
    for name in ('TRAIN_FREEZE.json','GPU_WATCHDOG.json','GPU_PROGRESS.json','GPU_RUNTIME_PREFLIGHT.json','SCORES_FREEZE.json','TRAIN_SUMMARY.json'):
        source=source.replace("HERE/'"+name+"'","RUN/'"+name+"'")
    source=source.replace("sha(HERE/'evaluate.py')","sha(RUN/'evaluate.py')")
    source=source.replace('time.monotonic()-CUDA0>=','time.monotonic()-CUDA0+PRIOR_GPU>=')
    source=source.replace('time.monotonic()-CUDA0+estimate<GPU_CAP','time.monotonic()-CUDA0+PRIOR_GPU+estimate<GPU_CAP')
    source=source.replace("'gpu_wall_cap_seconds':GPU_CAP,","'gpu_wall_cap_seconds':GPU_CAP,'prior_gpu_wall_upper_seconds':PRIOR_GPU,'technical_amendment_sha256':sha(RUN/'TECHNICAL_AMENDMENT.json'),")
    source=source.replace("state={'status':'INCOMPLETE','heldout_labels_opened':False,'arms':{}};done=threading.Event()","state={'status':'INCOMPLETE','heldout_labels_opened':False,'arms':{}};done=threading.Event();emergency_reserve=bytearray(1024**2)")
    source=source.replace("except Exception as exc:state['error_type']=type(exc).__name__","except BaseException as exc:\n        state['error_type']=type(exc).__name__;state['error_frames']=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]")
    source=source.replace('    finally:\n        state.update','    finally:\n        del emergency_reserve;gc.collect()\n        state.update')
    source=source.replace('gpu_wall_seconds=time.monotonic()-CUDA0 if CUDA0 else 0.,','gpu_wall_seconds=PRIOR_GPU+(time.monotonic()-CUDA0 if CUDA0 else 0.),prior_gpu_wall_upper_seconds=PRIOR_GPU,')
    (OUT/'train.py').write_text(source,encoding='utf-8')
    evaluator=(HERE/'evaluate.py').read_text().replace('import argparse,threading','import argparse,threading,sys\nsys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))')
    evaluator=evaluator.replace('def metrics(scores,truth,k=5):','RUN=Path(__file__).resolve().parent\n\ndef metrics(scores,truth,k=5):')
    for name in ('TRAIN_FREEZE.json','TRAIN_SUMMARY.json','SCORES_FREEZE.json','EVALUATION_FREEZE.json','EVALUATION_SUMMARY.json','EVALUATION_WATCHDOG.json'):
        evaluator=evaluator.replace("HERE/'"+name+"'","RUN/'"+name+"'")
    (OUT/'evaluate.py').write_text(evaluator,encoding='utf-8')
    save(OUT/'PREPARED.json',{'trainer_sha256':sha(OUT/'train.py'),'evaluator_sha256':sha(OUT/'evaluate.py'),'amendment_sha256':sha(OUT/'TECHNICAL_AMENDMENT.json'),'gpu_used':False,'data_values_read':'view index metadata only','host_cap_GiB':cap/1024**3})
    print('Prepared attempt02; host capGiB',cap/1024**3)
if __name__=='__main__':main()
