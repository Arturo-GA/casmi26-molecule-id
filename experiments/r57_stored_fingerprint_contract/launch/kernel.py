"""Label-independent stored-fingerprint contract fixture, CPU only."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import gzip,hashlib,json,importlib.util,shutil,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
EXPECTED_JSON = '{"index_sha256":"6b1723229c5a5d6247a56bb29d68748814966a3adb8d113c1fc1f67a85cde78d","reader_sha256":"ab055cc7ea46891e5961684c987306e752d814d29e8737da00fadd3669bd35e5","fp_bits_sha256":"c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677","tier_files":{"pc_mass.npy":{"bytes":847004040,"sha256":"e0d7b6d7f5640c1709ec52b235ee7e7ec4615efcb2e5cb80b7886d7d261f6d94"},"pc_off.npy":{"bytes":847004048,"sha256":"0aa81667eccdeeea3f521d621100a597104014504a6f19ad292401da03460392"},"pc_smiles.npy":{"bytes":5520120190,"sha256":"7a888630a74c1f84027dacf4dec804798d2bc18a40043eb901eca6f0b959f34e"}}}'

def utc():return datetime.now(timezone.utc).isoformat()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    started=time.monotonic();out=Path('/kaggle/working');assert shutil.disk_usage(out).free>=2*1024**3
    expected=json.loads(EXPECTED_JSON)
    index_paths=[p for p in Path('/kaggle/input').rglob('INDEX.json') if (p.parent/'fingerprint_index.py').exists()]
    assert len(index_paths)==1;root=index_paths[0].parent
    assert sha(root/'INDEX.json')==expected['index_sha256']
    assert sha(root/'fingerprint_index.py')==expected['reader_sha256']
    index=json.loads((root/'INDEX.json').read_text());verified={}
    for name,record in index['containers'].items():
        path=root/name;assert path.stat().st_size==record['bytes'],name
        digest=sha(path);assert digest==record['sha256'],name
        verified[name]=dict(bytes=record['bytes'],sha256=digest)
        print('CONTAINER_VERIFIED',name,round(time.monotonic()-started,1),flush=True)
        save(out/'verify_progress.json',dict(utc=utc(),containers_done=len(verified),containers_total=len(index['containers']),seconds=time.monotonic()-started))
    arrays={}
    for name,record in expected['tier_files'].items():
        path=root/'casmi26-pubchem-tier'/name
        assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],name
        arrays[name]=np.load(path,mmap_mode='r',allow_pickle=False)
    bit_paths=list(Path('/kaggle/input').rglob('fp_bits.npy'));assert len(bit_paths)==1
    assert sha(bit_paths[0])==expected['fp_bits_sha256']
    bits=np.load(bit_paths[0],allow_pickle=False);assert len(bits)==10226
    module_spec=importlib.util.spec_from_file_location('public_fingerprint_reader',root/'fingerprint_index.py')
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    reader=module.FingerprintIndex(root,collection='pubchem')
    n=reader.spec['rows'];assert n==105875489
    boundaries=[v for part in reader.parts for v in (part['start'],part['start']+part['rows']-1)]
    rows=np.unique(np.r_[np.random.default_rng(57057).choice(n,size=256,replace=False),boundaries]).astype(np.int64)
    packed,formulas,status=reader.get(rows,view='public')
    assert packed.shape==(len(rows),(len(bits)+7)//8)
    np.savez_compressed(out/'fingerprint_fixture.npz',source_rows=rows,packed=packed,formulas=formulas,status=status,fp_bits=bits)
    mass=arrays['pc_mass.npy'];offsets=arrays['pc_off.npy'];buf=arrays['pc_smiles.npy']
    assert len(mass)==n and len(offsets)==n+1 and offsets[-1]==len(buf)
    with gzip.open(out/'fixture_structures.jsonl.gz','wt',encoding='utf8',newline='\n') as f:
        for row in rows:
            row=int(row);a,b=int(offsets[row]),int(offsets[row+1])
            f.write(json.dumps(dict(source_row=row,mass=float(mass[row]),smiles=bytes(buf[a:b]).decode('ascii')),separators=(',',':'))+'\n')
    save(out/'SOURCE_VERIFY_COMPLETE.json',dict(utc=utc(),containers=verified,expected=expected,samples=len(rows),storage_parts=len(reader.parts),labels_read=False))
    names=['fingerprint_fixture.npz','fixture_structures.jsonl.gz','SOURCE_VERIFY_COMPLETE.json']
    report=dict(status='STORED_BYTE_FIXTURE_READY_FOR_LOCAL_RDKIT_CHECK',utc=utc(),seconds=time.monotonic()-started,samples=len(rows),
        storage_parts=len(reader.parts),valid_rows=int((status==0).sum()),invalid_rows=int((status==1).sum()),
        files={n:dict(sha256=sha(out/n),bytes=(out/n).stat().st_size) for n in names},gpu_used=False,labels_read=False,new_submission=False)
    save(out/'FIXTURE_COMPLETE.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
