import os,sys,time,json,base64,hashlib,subprocess,datetime,traceback
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
import requests
REPO='Arturo-GA/casmi26-molecule-id'
BASE='experiments/r78_v589_fresh_confirmation/'
BRANCH='codex/r78-v589-confirmation'
SOURCE='115ba86063591e1a3d434b86524c1a8398948b01'
CORE_REF='jarturo/casmi26-r78-v589-frozen-analogs'
REF='jarturo/casmi26-r78-v589-extlib-resume-cpu'
APIROOT='repos/'+REPO
def gh(args,body=None):
    r=subprocess.run(['gh','api',*args],input=None if body is None else json.dumps(body).encode(),capture_output=True,timeout=90)
    if r.returncode:raise RuntimeError(r.stderr.decode('utf8','replace')[:500])
    return json.loads(r.stdout)
def source(name,digest):
    d=gh([APIROOT+'/contents/'+BASE+name+'?ref='+SOURCE])
    b=base64.b64decode(d['content']);assert hashlib.sha256(b).hexdigest()==digest,name
    return b.decode()
def store_result(filename,obj):
    assert gh([APIROOT])['private'] is True
    path=APIROOT+'/contents/'+BASE+filename
    raw=(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    gitsha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    def existing():
        try:return gh([path+'?ref='+BRANCH])['sha']
        except RuntimeError as err:
            if '404' in str(err):return None
            raise
    prev=existing()
    if prev is None:
        body=dict(branch=BRANCH,message='Archive R78 '+filename,content=base64.b64encode(raw).decode())
        gh(['--method','PUT',path,'--input','-'],body)
    assert existing()==gitsha,'Different result exists; preserve it'
    print('VERIFIED_GITHUB',filename,gitsha,flush=True)
assert gh([APIROOT])['private'] is True
pre=source('prepare_offline.py','b6ed88b11c9ce38de87c3b2de73b02b8fc78cedc16b2263967f347199a9cd848')
scorer=source('evaluate.py','e0d93a919c0834e612f30b156bd0fcb9c83ea9d52816391144e053bf60fd980b').split("if __name__=='__main__':",1)[0]
api=KaggleApi();api.authenticate()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
print('POSTFLIGHT_READY',utc(),'PID',os.getpid(),'sources pinned',SOURCE,flush=True)
state='';deadline=time.monotonic()+4.5*3600
while time.monotonic()<deadline:
    try:current=str(api.kernels_status(REF).status).split('.')[-1]
    except (requests.RequestException,ConnectionError,TimeoutError) as err:
        print('read retry',type(err).__name__,flush=True);time.sleep(50);continue
    if current!=state:print(utc(),current,flush=True);state=current
    if state not in ('NEW_SCRIPT','QUEUED','RUNNING','INITIALIZING','PENDING'):break
    time.sleep(50)
if state!='COMPLETE':
    raise RuntimeError('Kaggle state '+state)
def get_output(name,limit=600000,ref=REF):
    request=ApiDownloadKernelOutputRequest();request.owner_slug,request.kernel_slug=ref.split('/');request.version_number=1;request.file_path=name
    with api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.download_kernel_output(request)
    if not isinstance(response,requests.Response):response=requests.get(response.url,stream=True,timeout=90)
    with response as f:
        f.raise_for_status();buf=bytearray()
        for part in f.iter_content(65536):
            if len(buf)+len(part)>limit:raise ValueError('Unexpected report size')
            buf.extend(part)
    return json.loads(buf)
report=get_output('r78_predictions.json')
v43=get_output('v43_execution_receipt.json',ref=CORE_REF)
assert report['core_v43_sha']==hashlib.sha256(json.dumps(v43,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert report['pre_ext_sha']=='c002cc95a04d45be28a4705a31bce6349124f0ad19fdc1d760a7d5adcbffe362'
assert not v43['placeholder_rows'] and not v43['main_errors']
assert all(name in v43['stages'] for name in ('gl','ice'))
allow=('smiles rejected (inchi round trip):','smiles rejected (element outside VALID_ATOM_NUM):','smiles rejected (elements ')
for name,stage in v43['stages'].items():
    assert stage.get('status')=='ok' and not stage.get('error') and not stage.get('n_pred_fail',0) and not stage.get('n_feat_fail',0) and stage.get('returncode',0) in (0,None),(name,stage)
    assert all(str(e).startswith(allow) for e in stage.get('errors',[])),(name,stage.get('errors'))
assert report['lock']==hashlib.sha256(json.dumps(report['rows'],sort_keys=True,separators=(',',':')).encode()).hexdigest()

src=pre+'\n'+scorer+"\nr=evaluate(json.loads("+repr(json.dumps(report,separators=(',',':')))+"),selected,choices78,bundle_clean,seal)\nprint('PAIRED_RESULT',json.dumps(r,allow_nan=False,separators=(',',':')))"
p=subprocess.run([sys.executable,'-B','-X','utf8','-u','-'],input=src.encode(),capture_output=True,timeout=600)
if p.returncode:raise RuntimeError(p.stderr.decode('utf-8','replace')[-1700:])
result=json.loads(next(line[len('PAIRED_RESULT '):] for line in p.stdout.decode().splitlines() if line.startswith('PAIRED_RESULT ')))
assert result['lock']==report['lock'] and result['groups']['all']['n']==40
result.update(core_kernel=CORE_REF,core_version=1,core_status='ERROR after completed cells 5-23; recovered by verified checkpoint',last_stage_status='COMPLETE',external_library=report['extlib'],kernel=REF,kernel_version=1,source_commit=SOURCE,v589_control_sha=report['control_predictions_sha'],query_sha=report['query_sha'],proposals_sha=report['proposals_sha'],reference_slice=report['reference_slice'],remote_seconds=v43.get('elapsed_seconds'),public_score_measured=False,competition_submission=False)
store_result('RESULTS.json',result)
print('PAIRED_RESULT',json.dumps(result,separators=(',',':')),flush=True)
