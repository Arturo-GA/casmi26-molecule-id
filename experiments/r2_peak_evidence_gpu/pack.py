"""Prepare compact per-peak evidence and frozen baselines for a private GPU input."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent; CACHE=HERE/'cache'; UP=HERE/'upload'
R1=HERE.parent/'r1_energy_isomers'
sys.path.insert(0,str(R1))
import features as f
T0=time.monotonic()
def log(s):print(f'[{time.monotonic()-T0:.1f}s] {s}',flush=True)
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')

def main():
    threadpool_limits(limits=1);UP.mkdir(exist_ok=True)
    if (UP/'input_manifest.json').exists():raise RuntimeError('Already frozen GPU input')
    pins=json.loads((CACHE/'READY.json').read_text())
    for name,sha in pins['files'].items():assert f.digest(CACHE/name)==sha
    assert f.digest(HERE/'PROTOCOL.txt')==pins['protocol_sha256']
    panel,bank,spectra=[json.loads((CACHE/name).read_text()) for name in ('panel.json','candidates.json','spectra.json')]
    keys=sorted({k for r in panel for k in r['candidates']});levels={};fps={}
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    for i,k in enumerate(keys):
        levels[k]=f.engine.fragment_levels(bank[k]['smiles'],max_breaks=2,max_bonds_2=65)
        assert abs(levels[k][0][0]-bank[k]['mass'])<.001
        fps[k]=generator.GetFingerprint(Chem.MolFromSmiles(bank[k]['smiles']))
        if (i+1)%10000==0:log(f'Fragments/fingerprints {i+1}/{len(keys)}')
    f.self_checks(panel,bank,spectra,levels)
    offsets=np.r_[0,np.cumsum([len(r['candidates']) for r in panel])];n=offsets[-1];P=64
    peaks=np.zeros((len(panel),2,P,5),np.float32)
    evidence=np.zeros((n,2,P,3),np.float16)
    phase=np.zeros((n,2,15),np.float32); structure=np.zeros((n,5),np.float32)
    truth=[];hard=[];proxy=[]
    for i,row in enumerate(panel):
        ks=row['candidates'];a,b=offsets[i:i+2];truth.append(ks.index(row['key']))
        similarity=DataStructs.BulkTanimotoSimilarity(fps[row['key']],[fps[k] for k in ks if k!=row['key']])
        hard.append(max(similarity)>=.65)
        phase[a:b]=f.extract_query(row,spectra,levels)
        structure[a:b]=[[bank[k]['heavy'],bank[k]['bonds'],bank[k]['rings'],
                        np.log1p(len(levels[k][1])),np.log1p(len(levels[k][2]))] for k in ks]
        weighted_masses=[]
        for j,side in enumerate(('low','high')):
            s=spectra[str(row[side+'_row'])];other=spectra[str(row[('high' if j==0 else 'low')+'_row'])]
            mz=np.asarray(s['mz']);it=np.asarray(s['it']);it=it/it.sum();npk=len(mz)
            common=f.shared_peaks(mz,np.asarray(other['mz']))
            peaks[i,j,:npk]=np.column_stack([mz/s['prec'],mz/1000,np.sqrt(it),it,common])
            one=np.stack([f.matches(mz,np.sort(np.concatenate(levels[k][:2]))) for k in ks])
            two=np.stack([f.matches(mz,levels[k][2]) for k in ks])&~one
            any_hit=one|two;rarity=any_hit/np.maximum(1,any_hit.sum(axis=0))
            evidence[a:b,j,:npk]=np.stack([one,two,rarity],axis=-1)
            weighted_masses.append(float(it@(mz/s['prec'])))
        proxy.append(1. if weighted_masses[0]>=weighted_masses[1] else -1.)
        if (i+1)%250==0:log(f'Packed {i+1}/{len(panel)} queries')
    assert np.isfinite(peaks).all() and np.isfinite(evidence).all()
    models=json.loads((R1/'runs/20261029T201320Z_ranking/models.json').read_text())
    frozen={}
    for arm in ('unordered','ordered'):
        x,names=f.encode(phase,structure,arm);m=models[arm];assert names==m['features']
        frozen['r1_'+arm]=((x-np.asarray(m['scaler_mean']))/np.asarray(m['scaler_scale']))@np.asarray(m['coefficients'])
    frozen['heuristic']=phase[:,:,0].mean(1)+.6*phase[:,:,1].mean(1)
    structure/=np.array([55,65,10,8,8],np.float32)
    np.savez_compressed(UP/'r2_inputs.npz',peaks=peaks,evidence=evidence,phase=phase,
                        structure=structure,offsets=offsets,truth=np.array(truth,np.int64),
                        hard=np.array(hard,bool),proxy_sign=np.array(proxy,np.float32),**frozen)
    public_rows=[{k:r[k] for k in ('key','split','scaffold','formula','low','high','source','instrument')} for r in panel]
    save(UP/'panel.json',public_rows)
    import shutil
    shutil.copyfile(HERE/'PROTOCOL.txt',UP/'PROTOCOL.txt')
    counts={s:sum(r['split']==s for r in panel) for s in sorted({r['split'] for r in panel})}
    manifest=dict(experiment='R2-PEAK-GPU',query_counts=counts,candidate_rows=int(n),
                  unique_structures=len(keys),max_candidates=int(np.diff(offsets).max()),
                  mean_candidates=float(np.diff(offsets).mean()),hard_query_count=int(sum(hard)),
                  n_peaks=P,oracle_formula=True,complete_eligible_formula_pools=True,
                  files={name:f.digest(UP/name) for name in ('r2_inputs.npz','panel.json','PROTOCOL.txt')},
                  source_hashes={str(p.relative_to(HERE.parent.parent)):f.digest(p) for p in
                    (HERE/'prepare.py',HERE/'pack.py',R1/'features.py',R1/'fragment_engine.py',
                     R1/'runs/20261029T201320Z_ranking/models.json')},elapsed_seconds=time.monotonic()-T0)
    save(UP/'input_manifest.json',manifest)
    save(UP/'dataset-metadata.json',dict(id='jarturo/casmi26-r2-peak-evidence-inputs',
        title='CASMI26 R2 peak evidence private experiment inputs',licenses=[dict(name='other')]))
    run=Path(os.environ.get('CASMI_RUN_DIR',CACHE));save(run/'metrics.json',manifest)
    log('PACK COMPLETE '+json.dumps(manifest))

if __name__=='__main__':main()
