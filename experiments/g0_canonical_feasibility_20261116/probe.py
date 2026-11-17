"""Bounded HTTP Range/schema probe. No target rows and no model execution."""
import ast, base64, hashlib, io, json, re, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
import requests
import numpy as np
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
CPU0,WALL0=time.process_time(),time.monotonic();TRANSFER=0
FILES=('casmi26-pubchem-tier/pc_mass.npy','casmi26-pubchem-tier/pc_off.npy','casmi26-pubchem-tier/pc_smiles.npy')
SMALL=('README.md','MANIFEST.json','MANIFEST_ANNOTATIONS.json','MANIFEST_SOURCES.json',
       'tier_match.json','FORMULA_COUNTS.json','FORMULA_JOINS.json','scripts/build_pop.py',
       'scripts/build_annot.py','scripts/build_sources.py','aligned_public_priors.py')
REPORT={'probes':[],'small_files':[],'downloaded_body_bytes':0,'targets_read':0}
def save(name,value):(HERE/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def sha(b):return hashlib.sha256(b).hexdigest()
def checkpoint():
    assert TRANSFER<=30*1024**2
    assert time.process_time()-CPU0<590
    assert sum(p.stat().st_size for p in DATA.rglob('*') if p.is_file())<=30*1024**2
    REPORT['downloaded_body_bytes']=TRANSFER
    REPORT['resources']={'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,**limits.memory()}
    save('PROBE.json',REPORT)
def extract_source():
    path=ROOT/'submissions/public_best_20261116/selected_source/casmi26-0-492-test-set-network-rerank.ipynb'
    nb=json.loads(path.read_text(encoding='utf-8'));blocks=[]
    def visit(n,origin):
        for i,c in enumerate(n['cells']):
            src=c.get('source',[]);src=''.join(src) if isinstance(src,list) else src
            blocks.append((f'{origin}/cell{i}',src))
            try:tree=ast.parse(src)
            except SyntaxError:continue
            for node in ast.walk(tree):
                if isinstance(node,ast.Constant) and isinstance(node.value,str) and '\n' in node.value:
                    blocks.append((f'{origin}/cell{i}/literal',node.value))
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in node.targets):
                    value=ast.literal_eval(node.value);raw=base64.b64decode(value,validate=True)
                    assert len(raw)<20_000_000
                    visit(json.loads(raw),origin+'/FROZEN')
    visit(nb,'Bstar');snippets=[]
    for origin,block in blocks:
        lines=block.splitlines()
        for i,line in enumerate(lines):
            if len(line)>1000:continue
            if any(k in line for k in ('pc_mass.npy','pc_off.npy','pc_smiles.npy','sha256_head_tail')):
                excerpt='\n'.join(s if len(s)<1000 else '[long embedded literal omitted]' for s in lines[max(0,i-8):i+10])
                snippets.append({'origin':origin,'line_1based':i+1,'excerpt':excerpt})
    save('SOURCE_EXCERPTS.json',{'source_sha256':limits.digest(path),'blocks':len(blocks),'snippets':snippets})
def get_url(client,name):
    q=ApiDownloadDatasetRequest();q.owner_slug='dmitriigluzdov';q.dataset_slug='casmi26-pubchem-popularity-prior'
    q.dataset_version_number=13;q.file_name=name
    return client.datasets.dataset_api_client.download_dataset(q).request.url
def bounded_get(url,name,start,end,total,etag=None):
    global TRANSFER
    expected=end-start+1;rec={'file':name,'range':[start,end],'expected_bytes':expected}
    REPORT['probes'].append(rec);checkpoint()
    with requests.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(15,45)) as r:
        rec.update(status=r.status_code,content_range=r.headers.get('Content-Range'),content_length=r.headers.get('Content-Length'),etag=r.headers.get('ETag'),
                   checksum_headers={k:v for k,v in r.headers.items() if k.lower() in ('x-goog-hash','x-goog-generation','x-goog-metageneration','last-modified')})
        checkpoint()
        if r.status_code!=206:
            rec['rejected_before_read']=True;checkpoint();raise RuntimeError('Server did not honor Range; no body read')
        assert r.headers.get('Content-Range')==f'bytes {start}-{end}/{total}','Wrong Content-Range'
        assert int(r.headers.get('Content-Length','0'))==expected,'Wrong partial Content-Length'
        assert r.headers.get('Content-Encoding','identity')=='identity','Encoded range not allowed'
        if etag is not None:assert r.headers.get('ETag')==etag,'ETag changed across ranges'
        body=r.raw.read(expected+1,decode_content=False);TRANSFER+=len(body)
        assert len(body)==expected,'Partial-body length mismatch'
        rec.update(body_bytes=len(body),sha256=sha(body));checkpoint()
        return body,rec.get('etag')
def main():
    DATA.mkdir(exist_ok=True);lim=limits.resource_limits();extract_source()
    inv=json.loads((HERE/'INVENTORY.json').read_text());sizes={f['name']:f['bytes'] for f in inv['files']}
    mounted=json.loads((ROOT/'submissions/public_best_20261116/run_v1/final_audits/v43_mounted_input_hashes.json').read_text())
    entries={name:next(r for r in mounted if r['path'].endswith('/'+inv['dataset']+'/'+name)) for name in FILES}
    selected={'dataset':inv['dataset'],'version':13,'range_files':[{ 'name':n,'bytes':sizes[n]} for n in FILES],
              'small_files':[{'name':n,'bytes':sizes[n]} for n in SMALL],'body_cap_bytes':30*1024**2,
              'protocol_sha256':limits.digest(HERE/'PROTOCOL.txt'),'code_sha256':limits.digest(Path(__file__)),
              'inventory_sha256':limits.digest(HERE/'INVENTORY.json'),'created_utc':limits.utc()}
    assert not (HERE/'SELECTION.json').exists(),'Preserve initial selection/attempt'
    save('SELECTION.json',selected);REPORT.update(selection_sha256=limits.digest(HERE/'SELECTION.json'),resource_limits=lim)
    checkpoint();api=KaggleApi();api.authenticate()
    try:
        with api.build_kaggle_client() as client:
            # Small files use the already bounded version-pinned downloader; no code is executed.
            limits.DATA=DATA;limits.DATASET=inv['dataset'];limits.VERSION=13;limits.STORAGE_LIMIT=30*1024**2;limits.FILE='__none__'
            global TRANSFER
            for name in SMALL:
                rec=limits.specific_download(client,'dmitriigluzdov','casmi26-pubchem-popularity-prior',name,sizes[name]+4096)
                assert rec['file_bytes']==sizes[name]
                TRANSFER+=rec['download_bytes'];REPORT['small_files'].append(rec);checkpoint()
            arrays=[]
            for name in FILES:
                assert entries[name]['bytes']==sizes[name]
                url=get_url(client,name)
                body,etag=bounded_get(url,name,0,1023,sizes[name])
                f=io.BytesIO(body);version=np.lib.format.read_magic(f)
                assert version==(1,0),'Unexpected NPY version; needs review'
                shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
                assert not dtype.hasobject and not fortran and len(shape)==1
                header=f.tell();assert header+int(np.prod(shape))*dtype.itemsize==sizes[name]
                info={'file':name,'shape':list(shape),'dtype':dtype.str,'fortran':fortran,'data_offset':header,'file_bytes':sizes[name],'etag':etag}
                h,_=bounded_get(url,name,0,(4<<20)-1,sizes[name],etag)
                t,_=bounded_get(url,name,sizes[name]-(4<<20),sizes[name]-1,sizes[name],etag)
                info['sha256_head_tail']=sha(h+t);info['mounted_head_tail_match']=info['sha256_head_tail']==entries[name]['sha256_head_tail']
                assert info['mounted_head_tail_match'],'Actual mounted head/tail mismatch'
                # Store bytes under ignored data only; do not parse or display SMILES payload.
                safe=Path(name).name
                (DATA/(safe+'.head.bin')).write_bytes(h);(DATA/(safe+'.tail.bin')).write_bytes(t)
                arrays.append(info);REPORT['arrays']=arrays;checkpoint()
            assert arrays[0]['shape'][0]+1==arrays[1]['shape'][0]
            REPORT['status']='RANGE_AND_SCHEMA_VERIFIED'
    except Exception as exc:
        REPORT.update(status='STOPPED',error_type=type(exc).__name__,error=str(exc)[:180] if isinstance(exc,(AssertionError,RuntimeError)) else 'Network/IO failure; URL intentionally omitted')
        checkpoint();raise RuntimeError(REPORT['error']) from None
    checkpoint();print(json.dumps({'status':REPORT['status'],'arrays':REPORT.get('arrays',[]),'downloaded_body_bytes':TRANSFER,'resources':REPORT['resources']}),flush=True)
if __name__=='__main__':main()
