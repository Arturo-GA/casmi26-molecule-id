"""Download small source/manifest inputs only; never execute downloaded code."""
import concurrent.futures,json,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).parent
CLI=r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\kaggle.exe'
jobs=[]
for inv in (ROOT/'inventories').glob('*.json'):
    ds=inv.stem.replace('__','/')
    for row in json.loads(inv.read_text(encoding='utf-8-sig')):
        name=row['name']
        if name.endswith(('.py','.json','.md','.txt')) and row['size']<1000000:
            jobs.append((ds,name))
def fetch(job):
    ds,name=job
    dest=ROOT/'external'/ds.replace('/','__')/pathlib.PurePosixPath(name).parent
    dest.mkdir(parents=True,exist_ok=True)
    p=subprocess.run([CLI,'datasets','download',ds,'-f',name,'-p',str(dest),'-q'],capture_output=True,text=True)
    return dict(dataset=ds,file=name,returncode=p.returncode,message=(p.stdout+p.stderr)[-500:])
if '--retry' in sys.argv:
    previous=json.loads((ROOT/'download_audit.json').read_text())
    results=[r for r in previous if r['returncode']==0]
    failed=[r for r in previous if r['returncode']!=0]
    for i,r in enumerate(failed):
        result=fetch((r['dataset'],r['file']));results.append(result)
        if result['returncode']:
            results.extend(failed[i+1:]);break
        time.sleep(2)
else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(fetch,jobs))
(ROOT/'download_audit.json').write_text(json.dumps(results,indent=2))
print('Files',len(results),'success',sum(x['returncode']==0 for x in results),flush=True)
for row in results:
    if row['returncode']:print(row)
