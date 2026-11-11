"""Offline checkpoint, schema, fragment and local-model smoke checks."""
import sys,os,hashlib,json,zipfile,subprocess,time
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    begin=time.monotonic();payload=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(payload))
    tensor_only='--tensor-only' in sys.argv;cpu_only='--cpu-only' in sys.argv
    fixture=np.load(payload/'student_fixture.npz');meta=json.loads((payload/'student_fixture.json').read_text());checked=0
    if not tensor_only:
        if not cpu_only:subprocess.run([sys.executable,str(payload/'rdkit_bootstrap.py')],check=True,timeout=300)
        import pyarrow.parquet as pq
        from rdkit import rdBase
        from chemistry_runtime import candidate
        from fusion import checks
        from check_contracts import run_checks
        assert rdBase.rdkitVersion=='2026.03.3';allowed={'molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units'}
        q=pq.read_table(payload/'queries.parquet',use_threads=False);assert len(q)==36 and set(q.column_names)==allowed and len(set(q.column('molecule_id').to_pylist()))==12
        for i,row in enumerate(meta['molecules']):
            actual=candidate(row['smiles']);assert actual['supported']
            for field in ['molecular_fp','ion_fp','descriptors','mass']:
                np.testing.assert_array_equal(actual[field],fixture[f'{i}_{field}']);checked+=1
        checks()
        contract=run_checks(out/'reference_fixtures');assert contract['status']=='PASS';checked+=contract['csr_cases']
    if not cpu_only:
        import torch,copy
        from student_model import Presence
        torch.set_num_threads(1);assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False
        for seed in [27011,27012,27013]:
            ck=torch.load(payload/f'r28_full_{seed}.pt',map_location='cpu',weights_only=True);model=Presence(ck['input_dim'],'full');model.load_state_dict(ck['state_dict']);model.eval();gpu=copy.deepcopy(model).cuda()
            for i,row in enumerate(meta['molecules']):
                n=len(fixture[f'{i}_mass']);one=np.eye(3,dtype=np.float32)[np.full(n,i%3)];desc=fixture[f'{i}_descriptors']
                x=np.concatenate([np.repeat(np.unpackbits(fixture[f'{i}_molecular_fp'])[None,:],n,axis=0),np.unpackbits(fixture[f'{i}_ion_fp'],axis=1),(desc[:,None,:]*one[:,:,None]).reshape(n,-1),one],axis=1).astype(np.float32)
                with torch.inference_mode():
                    cpu=model(torch.tensor(x)).numpy();cuda=gpu(torch.tensor(x,device='cuda')).cpu().numpy()
                np.testing.assert_allclose(cpu,cuda,rtol=1e-3,atol=1e-4);checked+=len(x)
        if not tensor_only:
            pins=json.loads((payload/'checkpoint_pins.json').read_text());input_root=Path('/kaggle/input');validated=[]
            for name,digest in {**pins['sanpier'],'fpnet_fold1.pt':pins['fold1'],'check_inputs_fold1.json':pins['fold1_inputs_sha256']}.items():
                found=[p for p in input_root.rglob(name) if sha(p)==digest]
                if not found:
                    archives=list(input_root.rglob('casmi_spectrum_model_v1.zip'));assert len(archives)==1,name
                    with zipfile.ZipFile(archives[0]) as z:
                        members=[n for n in z.namelist() if n.endswith('/'+name) or n==name];assert len(members)==1,name
                        with z.open(members[0]) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
                validated.append(name)
            (out/'public_checkpoint_pins.json').write_text(json.dumps(validated,indent=2))
    result=dict(status='PASS_PREFLIGHT',checks=checked,cpu_only=cpu_only,tensor_only=tensor_only,seconds=time.monotonic()-begin,confirmation_read=False)
    (out/('preflight_cpu.json' if cpu_only else 'preflight_tensor.json' if tensor_only else 'preflight.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
