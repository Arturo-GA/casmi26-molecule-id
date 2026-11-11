"""Pack graph, fingerprint, spectrum and frozen R1 evidence into portable arrays."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,sys,time,shutil
from pathlib import Path
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;CACHE=HERE/'cache';UP=HERE/'upload';R1=HERE.parent/'r1_energy_isomers'
sys.path.insert(0,str(R1));import features as f
T0=time.monotonic()
def log(s):print(f'[{time.monotonic()-T0:.1f}s] {s}',flush=True)
def save(p,v):Path(p).write_text(json.dumps(v,separators=(',',':'),allow_nan=False),encoding='utf-8')

def graph(smiles):
    mol=Chem.MolFromSmiles(smiles);nodes=[];src=[];dst=[];edge=[]
    for a in mol.GetAtoms():
        nodes.append([a.GetAtomicNum(),min(a.GetDegree(),8),max(0,min(6,a.GetFormalCharge()+3)),
                      min(a.GetTotalNumHs(),4),int(a.GetIsAromatic()),int(a.IsInRing()),min(int(a.GetHybridization()),8)])
    types={Chem.BondType.SINGLE:1,Chem.BondType.DOUBLE:2,Chem.BondType.TRIPLE:3,Chem.BondType.AROMATIC:4}
    for b in mol.GetBonds():
        x,y=b.GetBeginAtomIdx(),b.GetEndAtomIdx();attr=[types.get(b.GetBondType(),5),int(b.GetIsConjugated()),int(b.IsInRing())]
        src.extend([x,y]);dst.extend([y,x]);edge.extend([attr,attr])
    return np.array(nodes,np.uint8),np.array(src,np.int16),np.array(dst,np.int16),np.array(edge,np.uint8)

def main():
    threadpool_limits(limits=1);UP.mkdir(exist_ok=True)
    if (UP/'input_manifest.json').exists():raise RuntimeError('Already frozen R3 inputs')
    pins=json.loads((CACHE/'READY.json').read_text())
    for name,sha in pins['files'].items():assert f.digest(CACHE/name)==sha
    assert f.digest(HERE/'PROTOCOL.txt')==pins['protocol_sha256']
    panel=json.loads((CACHE/'panel.json').read_text());bank=json.loads((CACHE/'molecules.json').read_text())
    with np.load(CACHE/'spectra.npz') as s:mz,it,prec=[s[k] for k in ('mz','it','prec')]
    keys=sorted(bank);lookup={k:i for i,k in enumerate(keys)};levels={};fps=[];bits=[]
    nodes=[];sources=[];dests=[];edges=[];node_offsets=[0];edge_offsets=[0]
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    for i,k in enumerate(keys):
        p=bank[k];smiles=p['smiles'];lv=f.engine.fragment_levels(smiles,max_breaks=2,max_bonds_2=65)
        assert abs(lv[0][0]-p['mass'])<.001;levels[k]=lv
        mol=Chem.MolFromSmiles(smiles);fp=generator.GetFingerprint(mol);fps.append(fp)
        bits.append(np.packbits(generator.GetFingerprintAsNumPy(mol)))
        nd,ss,dd,ee=graph(smiles);nodes.append(nd);sources.append(ss);dests.append(dd);edges.append(ee)
        node_offsets.append(node_offsets[-1]+len(nd));edge_offsets.append(edge_offsets[-1]+len(ss))
        if (i+1)%10000==0:log(f'Graphs/fragments {i+1}/{len(keys)}')
    offsets=np.r_[0,np.cumsum([len(r['candidates']) for r in panel])];total=int(offsets[-1])
    cand=np.empty(total,np.int32);physical=np.empty(total,np.float32);truth=np.empty(len(panel),np.int64)
    negatives=np.full((len(panel),16),-1,np.int16);hard=np.zeros(len(panel),bool)
    model=json.loads((R1/'runs/20261029T201320Z_ranking/models.json').read_text())['ordered']
    for i,row in enumerate(panel):
        ks=row['candidates'];a,b=offsets[i:i+2];cids=[lookup[k] for k in ks];cand[a:b]=cids
        target=ks.index(row['key']);truth[i]=target
        sims=np.array(DataStructs.BulkTanimotoSimilarity(fps[lookup[row['key']]],[fps[j] for j in cids]))
        sims[target]=-1;order=np.argsort(-sims,kind='stable');order=order[order!=target][:16]
        negatives[i,:len(order)]=order;hard[i]=sims.max()>=.65
        spectra={}
        for j,side in enumerate(('low','high')):
            valid=it[i,j]>0;spectra[str(row[side+'_row'])]=dict(mz=mz[i,j,valid],it=it[i,j,valid],prec=float(prec[i,j]))
        phase=f.extract_query(row,spectra,levels)
        structure=np.array([[bank[k]['heavy'],bank[k]['bonds'],bank[k]['rings'],
                             np.log1p(len(levels[k][1])),np.log1p(len(levels[k][2]))] for k in ks])
        x,names=f.encode(phase,structure,'ordered');assert names==model['features']
        physical[a:b]=((x-np.array(model['scaler_mean']))/np.array(model['scaler_scale']))@np.array(model['coefficients'])
        if (i+1)%1000==0:log(f'Physical evidence {i+1}/{len(panel)}')
    spectra=np.stack([mz/1000,mz/prec[:,:,None],np.sqrt(it),np.log1p(100*it)/np.log(101),
                      (prec[:,:,None]-mz)/1000],axis=-1).astype(np.float32)
    spectra[it==0]=0
    ce=np.array([[r['low']/100,r['high']/100] for r in panel],np.float32)
    metadata=np.stack([ce,prec/1000,np.log1p((it>0).sum(2))/5],axis=-1).astype(np.float32)
    np.savez_compressed(UP/'r3_arrays.npz',spectra=spectra,metadata=metadata,fp_bits=np.stack(bits),
        nodes=np.concatenate(nodes),edge_src=np.concatenate(sources),edge_dst=np.concatenate(dests),
        edge_attr=np.concatenate(edges),node_offsets=np.array(node_offsets,np.int64),edge_offsets=np.array(edge_offsets,np.int64),
        cand_ids=cand,offsets=offsets,truth=truth,negative_local=negatives,hard=hard,physical=physical)
    save(UP/'panel.json',[{k:r[k] for k in ('key','formula','scaffold','source','instrument','split')} for r in panel])
    save(UP/'molecules.json',[dict(key=k,smiles=bank[k]['smiles']) for k in keys])
    shutil.copyfile(HERE/'PROTOCOL.txt',UP/'PROTOCOL.txt')
    manifest=dict(experiment='R3-GRAPH-RESIDUAL',counts={s:sum(r['split']==s for r in panel) for s in sorted({r['split'] for r in panel})},
        molecule_count=len(keys),candidate_rows=total,nodes=int(node_offsets[-1]),directed_edges=int(edge_offsets[-1]),
        hard_counts={s:int(sum(hard[i] for i,r in enumerate(panel) if r['split']==s)) for s in sorted({r['split'] for r in panel})},
        oracle_formula=True,files={n:f.digest(UP/n) for n in ('r3_arrays.npz','panel.json','molecules.json','PROTOCOL.txt')},
        source_hashes={str(p.relative_to(HERE.parent.parent)):f.digest(p) for p in (HERE/'prepare.py',HERE/'pack.py',R1/'features.py',R1/'fragment_engine.py')},
        elapsed_seconds=time.monotonic()-T0)
    save(UP/'input_manifest.json',manifest)
    save(UP/'dataset-metadata.json',dict(id='jarturo/casmi26-r3-graph-residual-inputs',title='CASMI26 R3 Graph Residual Private Inputs',licenses=[dict(name='other')]))
    run=Path(os.environ.get('CASMI_RUN_DIR',CACHE));save(run/'metrics.json',manifest)
    log('PACK COMPLETE '+json.dumps(manifest))

if __name__=='__main__':main()
