"""Pinned public coordinates/metadata only; no spectra and no remote execution."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import concurrent.futures,hashlib,json,math,sys,time,urllib.request,urllib.parse
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/g0_novelty_20261116'))
from inventory_sources import windows_cpu_affinity,peak_working_set_bytes
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    start=time.monotonic();cpu=time.process_time();affinity=windows_cpu_affinity()
    m=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
    selected=[r for r in m['files'] if r['path'].endswith('/coord.xyz') or Path(r['path']).name=='protomers' or r['path'] in ('README.md','compounds')]
    selection=dict(commit=m['commit'],files=selected,bytes=sum(r['bytes'] for r in selected),spectra_selected=False)
    out=HERE/'COORDINATE_SELECTION.json';assert not out.exists();out.write_text(json.dumps(selection,indent=2)+'\n')
    assert selection['bytes']+m['downloaded_bytes']<20_000_000
    def get(r):
        rel=Path(r['path']);assert not rel.is_absolute() and '..' not in rel.parts
        url='https://raw.githubusercontent.com/grimme-lab/QCxMS2-CID-data/'+m['commit']+'/'+urllib.parse.quote(r['path'])
        req=urllib.request.Request(url,headers={'User-Agent':'CASMI-public-data-audit/1.0'})
        with urllib.request.urlopen(req,timeout=30) as response:b=response.read(r['bytes']+1)
        assert len(b)==r['bytes']
        blob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest();assert blob==r['git_blob_sha']
        p=HERE/'data/source'/rel;p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();p.write_bytes(b)
        return dict(**r,source_url=url,sha256=sha(b))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:receipts=list(ex.map(get,selected))
    by_compound=defaultdict(list)
    for r in receipts:
        if not r['path'].endswith('/coord.xyz'):continue
        text=(HERE/'data/source'/r['path']).read_text();lines=text.splitlines();n=int(lines[0]);atomlines=[v for v in lines[2:] if v.strip()]
        assert len(atomlines)==n
        atoms=[]
        for line in atomlines:
            values=line.split();assert len(values)==4
            assert all(math.isfinite(float(v)) for v in values[1:])
            symbol=values[0];assert symbol.isalpha() and symbol[0].isupper();atoms.append(symbol)
        counts=Counter(atoms);order=(['C'] if 'C' in counts else [])+(['H'] if 'C' in counts and 'H' in counts else [])+sorted(k for k in counts if k not in ({'C','H'} if 'C' in counts else set()))
        formula=''.join(e+(str(counts[e]) if counts[e]!=1 else '') for e in order)
        by_compound[r['path'].split('/')[0]].append(dict(path=r['path'],n_atoms=n,atom_inventory=dict(counts),formula_xyz=formula,comment=lines[1]))
    groups=defaultdict(set)
    for name,rows in by_compound.items():
        for formula in {r['formula_xyz'] for r in rows}:groups[formula].add(name)
    same=[dict(formula_xyz=f,compound_directories=sorted(v)) for f,v in groups.items() if len(v)>1]
    result=dict(status='COORDINATE_METADATA_CENSUS_COMPLETE',commit=m['commit'],compounds=len(by_compound),coordinate_files=sum(map(len,by_compound.values())),
        by_compound=dict(by_compound),same_atomic_inventory_across_compounds=same,
        within_compound_inventory_disagreements=[k for k,v in by_compound.items() if len({r['formula_xyz'] for r in v})!=1],
        charge_verified_from_xyz=False,connectivity_identity_verified=False,repository_license=m['license'],license_named_files=m['license_named_files'],
        receipts=receipts,downloaded_this_stage_bytes=sum(r['bytes'] for r in receipts),total_downloaded_bytes=m['downloaded_bytes']+sum(r['bytes'] for r in receipts),
        code_sha256=sha(Path(__file__).read_bytes()),selection_sha256=sha(out.read_bytes()),
        resources=dict(cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_working_set_bytes=peak_working_set_bytes(),affinity=affinity,gpu_hours=0,rental_usd=0))
    assert result['total_downloaded_bytes']<20_000_000 and result['resources']['peak_working_set_bytes']<1024**3
    p=HERE/'COORDINATE_CENSUS.json';assert not p.exists();p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('by_compound','receipts')},ensure_ascii=False))
    print(json.dumps({k:sorted({r['formula_xyz'] for r in v}) for k,v in by_compound.items()}))
    print('HISTAMINE_PROTOMERS', (HERE/'data/source/histamine/protomers').read_text())
    print('COMPOUNDS', (HERE/'data/source/compounds').read_text()[:1500])
if __name__=='__main__':main()
