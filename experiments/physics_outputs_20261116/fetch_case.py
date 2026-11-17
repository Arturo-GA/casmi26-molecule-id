"""Download eight explicitly frozen published output files; never execute them."""
import hashlib,json,urllib.request,urllib.parse
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    m=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
    previous=json.loads((HERE/'COORDINATE_CENSUS.json').read_text())['total_downloaded_bytes']
    paths=['histamine/exp_cid25.dat.csv','histamine/exp_hcd70.dat.csv']
    paths += [f'histamine/{p}/qcxms2_wb97x3c_gfn2_{energy}eV_mthr50.csv' for p in ['1','2','3'] for energy in ['0.3','0.45']]
    by_path={r['path']:r for r in m['files']};selected=[by_path[p] for p in paths]
    assert len(selected)==8 and previous+sum(r['bytes'] for r in selected)<20_000_000
    s=HERE/'CASE_SELECTION.json';assert not s.exists();s.write_text(json.dumps(dict(commit=m['commit'],files=selected,
        protocol_sha256=sha((HERE/'COMPARISON_PROTOCOL.txt').read_bytes())),indent=2)+'\n')
    receipts=[]
    for r in selected:
        url='https://raw.githubusercontent.com/grimme-lab/QCxMS2-CID-data/'+m['commit']+'/'+urllib.parse.quote(r['path'])
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'CASMI-public-output-audit/1.0'}),timeout=30) as response:b=response.read(r['bytes']+1)
        assert len(b)==r['bytes'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['git_blob_sha']
        p=HERE/'data/source'/r['path'];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();p.write_bytes(b)
        receipts.append(dict(**r,url=url,sha256=sha(b)))
    f=HERE/'CASE_FREEZE.json';assert not f.exists();f.write_text(json.dumps(dict(commit=m['commit'],files=receipts,
        downloaded_this_stage_bytes=sum(r['bytes'] for r in receipts),total_downloaded_bytes=previous+sum(r['bytes'] for r in receipts),
        selection_sha256=sha(s.read_bytes()),protocol_sha256=sha((HERE/'COMPARISON_PROTOCOL.txt').read_bytes()),
        code_sha256=sha(Path(__file__).read_bytes()),scores_computed=False,license='UNKNOWN'),indent=2)+'\n')
    print(json.dumps({'files':len(receipts),'total_downloaded_bytes':previous+sum(r['bytes'] for r in receipts),'scores_computed':False,'license':'UNKNOWN'}))
if __name__=='__main__':main()
