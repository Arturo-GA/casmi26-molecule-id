"""Build R6/R8 inference features from spectra and retrieved candidates, without labels."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
import fragment_engine as engine
from pack_helpers import graph,choose_views,ce
ADDUCTS={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}

def pack_views(frame,ids):
    spectra=np.zeros((len(ids),4,128,6),np.float32);metadata=np.zeros((len(ids),4,11),np.float32);valid=np.zeros((len(ids),4),bool)
    grouped={str(mid):g for mid,g in frame.groupby('molecule_id',sort=False)};audit=[]
    for i,mid in enumerate(ids):
        records={}
        for j,row in enumerate(grouped[mid].to_dict('records')):
            ad=row['adduct'];pr=float(row['precursor_mz'])
            if ad not in ADDUCTS:continue
            x=np.asarray(row['ms2_mzs'],float);y=np.asarray(row['ms2_normalized_intensities'],float)
            if len(x)!=len(y):continue
            keep=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<pr-1.5)&(y>0);x,y=x[keep],y[keep]
            if len(x)<5:continue
            bpi=row.get('base_peak_intensity');bpi=float(bpi) if bpi is not None and np.isfinite(bpi) else 0.
            records[j]=dict(row=j,quality=(len(x),bpi),adduct=ad,prec=pr,neutral=pr-ADDUCTS[ad],ce=ce(row['collision_energy_ev'],row['collision_energy_orig_units']),x=x,y=y)
        selected=choose_views(records) if records else []
        for j,v in enumerate(selected):
            x,y=v['x'],v['y'];pr=v['prec'];nm=v['neutral']
            ix=np.argsort(-y,kind='stable')[:128];ix=ix[np.argsort(x[ix])];x,y=x[ix],y[ix];y=y/y.max();n=len(x)
            spectra[i,j,:n]=np.stack([x/1000,x/pr,np.sqrt(y),np.log1p(100*y)/np.log(101),(pr-x)/1000,x/nm],axis=1)
            mean,spread,known,mixed=v['ce'];metadata[i,j,:7]=[pr/1000,nm/1000,mean/100,known,mixed,spread/100,np.log1p(n)/5]
            metadata[i,j,7+list(ADDUCTS).index(v['adduct'])]=1;valid[i,j]=True
        audit.append(dict(molecule_id=mid,available=len(records),selected=len(selected),known_ce=int(metadata[i,:,3].sum())))
    return spectra,metadata,valid,audit

def main():
    payload=Path(sys.argv[1]);work=Path(sys.argv[2]);out=work/'r10_features';out.mkdir(exist_ok=True);start=time.monotonic();RDLogger.DisableLog('rdApp.*')
    baseline=pd.read_csv(work/'r10_baseline_0479.csv',dtype=str,keep_default_na=False);ids=baseline.molecule_id.tolist()
    frame=pd.read_parquet(payload/'queries.parquet');context=json.loads((work/'r10_candidate_context.json').read_text())
    pools={};all_smiles={}
    for mid,answer in baseline.itertuples(index=False):
        values=list(dict.fromkeys(answer.split(';')+context.get(mid,[])))[:500]
        pools[mid]=values
        for smi in values:all_smiles.setdefault(smi,len(all_smiles))
    smiles=list(all_smiles);generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    molecules=[];f1=[];f2=[];o1=[0];o2=[0];structure=[];fp=[];nodes=[];src=[];dst=[];edges=[];no=[0];eo=[0]
    assert engine.HAVE_NUMBA,'Refuse slow Python fragment fallback'
    for i,smi in enumerate(smiles):
        mol=Chem.MolFromSmiles(smi);supported=mol is not None and len(Chem.GetMolFrags(mol))==1 and Chem.GetFormalCharge(mol)==0 and 8<=mol.GetNumHeavyAtoms()<=55 and mol.GetNumBonds()<=65
        mass=rdMolDescriptors.CalcExactMolWt(mol) if mol is not None else 0.
        supported=supported and 150<=mass<=750
        lv=engine.fragment_levels(smi,max_breaks=2,max_bonds_2=65) if supported else None
        if lv is None or abs(lv[0][0]-mass)>.001:lv=None;supported=False
        vec=np.zeros(6,np.float32)
        if supported:
            one=np.sort(np.concatenate(lv[:2]));two=lv[2];f1.append(one);f2.append(two)
            vec[:]=[mol.GetNumHeavyAtoms()/55,mol.GetNumBonds()/65,mol.GetRingInfo().NumRings()/10,np.log1p(len(one))/8,np.log1p(len(two))/8,1.]
            o1.append(o1[-1]+len(one));o2.append(o2[-1]+len(two))
        else:o1.append(o1[-1]);o2.append(o2[-1])
        structure.append(vec);safe=smi if supported else 'CC';sm=Chem.MolFromSmiles(safe)
        fp.append(np.packbits(generator.GetFingerprintAsNumPy(sm)))
        nd,ss,dd,ee=graph(safe);nodes.append(nd);src.append(ss);dst.append(dd);edges.append(ee);no.append(no[-1]+len(nd));eo.append(eo[-1]+len(ss))
        molecules.append(dict(smiles=smi,formula=rdMolDescriptors.CalcMolFormula(mol) if mol is not None else 'INVALID',supported=bool(supported)))
        if (i+1)%5000==0:print('R10 FRAGMENTS',i+1,'/',len(smiles),'seconds',round(time.monotonic()-start,1),flush=True)
    assert f1 and f2
    np.savez_compressed(out/'fragments.npz',one=np.concatenate(f1),two=np.concatenate(f2),one_offsets=np.array(o1,np.int64),two_offsets=np.array(o2,np.int64),structure=np.stack(structure))
    (out/'fragments_ready.json').write_text(json.dumps(dict(fragments_sha256=hashlib.sha256((out/'fragments.npz').read_bytes()).hexdigest())))
    spectra,metadata,valid,views=pack_views(frame,ids);offsets=[0];cids=[]
    for mid in ids:
        cids.extend(all_smiles[s] for s in pools[mid]);offsets.append(len(cids))
    np.savez_compressed(out/'arrays.npz',spectra=spectra,metadata=metadata,view_valid=valid,offsets=np.array(offsets,np.int64),cand_ids=np.array(cids,np.int32),
        fp_bits=np.stack(fp),nodes=np.concatenate(nodes),edge_src=np.concatenate(src),edge_dst=np.concatenate(dst),edge_attr=np.concatenate(edges),node_offsets=np.array(no,np.int64),edge_offsets=np.array(eo,np.int64))
    (out/'molecules.json').write_text(json.dumps(molecules));(out/'panel.json').write_text(json.dumps([dict(molecule_id=mid) for mid in ids]))
    (out/'candidate_pools.json').write_text(json.dumps(pools))
    report=dict(queries=len(ids),unique_candidates=len(smiles),candidate_rows=len(cids),unsupported_candidates=sum(not r['supported'] for r in molecules),unsupported_queries=int((~valid.any(1)).sum()),views=views,elapsed_seconds=time.monotonic()-start)
    (work/'r10_feature_preparation.json').write_text(json.dumps(report,indent=2));print('R10 PACK COMPLETE',json.dumps({k:v for k,v in report.items() if k!='views'}),flush=True)

if __name__=='__main__':main()
