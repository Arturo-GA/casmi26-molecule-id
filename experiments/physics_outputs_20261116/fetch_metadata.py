"""Read only public GitHub metadata; never execute or clone remote code."""
import hashlib,json,time,urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE='https://api.github.com/repos/grimme-lab/QCxMS2-CID-data'
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    assert not (HERE/'SOURCE_MANIFEST.json').exists()
    data=HERE/'data';data.mkdir(exist_ok=True)
    downloaded=0;calls=[]
    def fetch(url,name):
        nonlocal downloaded
        request=urllib.request.Request(url,headers={'User-Agent':'CASMI-public-metadata-audit/1.0','Accept':'application/vnd.github+json'})
        with urllib.request.urlopen(request,timeout=30) as response:
            raw=response.read(2_000_001)
        assert len(raw)<=2_000_000
        downloaded+=len(raw);assert downloaded<=20_000_000
        p=data/name;assert not p.exists();p.write_bytes(raw)
        calls.append(dict(url=url,bytes=len(raw),sha256=digest(raw)))
        return json.loads(raw)
    repo=fetch(BASE,'repository_metadata.json')
    commit=fetch(BASE+'/commits/main','commit_metadata.json')
    tree=fetch(BASE+'/git/trees/'+commit['commit']['tree']['sha']+'?recursive=1','tree_metadata.json')
    assert not tree.get('truncated')
    blobs=[r for r in tree['tree'] if r['type']=='blob']
    result=dict(repository=repo['full_name'],commit=commit['sha'],commit_date=commit['commit']['committer']['date'],
        tree_sha=commit['commit']['tree']['sha'],license=repo.get('license'),
        license_named_files=[r for r in blobs if any(t in Path(r['path']).name.casefold() for t in ['license','licence','copying'])],
        files=[dict(path=r['path'],bytes=r.get('size'),git_blob_sha=r['sha']) for r in blobs],
        file_count=len(blobs),repository_file_bytes=sum(r.get('size',0) for r in blobs),
        downloaded_bytes=downloaded,requests=calls,remote_code_executed=False,
        protocol_sha256=digest((HERE/'PROTOCOL.txt').read_bytes()),code_sha256=digest(Path(__file__).read_bytes()))
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['files','requests']},ensure_ascii=False))
    print('XYZ_FILES',json.dumps([r for r in result['files'] if r['path'].lower().endswith('.xyz')]))
    print('HISTAMINE_FILES',json.dumps([r for r in result['files'] if r['path'].startswith('histamine/')]))
if __name__=='__main__':main()
