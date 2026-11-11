"""Score returned candidates from structure only; save benchmark ordering, never submit."""
import sys,os,json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from chemistry_runtime import candidate,clean,matches
from student_model import Presence
from fusion import fuse

@torch.inference_mode()
def score_feature(features,models,weights,query):
    mol=np.repeat(np.unpackbits(features['molecular_fp'])[None,:],len(features['mass']),axis=0)
    frag=np.unpackbits(features['ion_fp'],axis=1);n=len(frag);desc=features['descriptors'];all_scores=[]
    for model,pw in zip(models,weights):
        scores=[]
        for e,energy in enumerate([20,40,60]):
            one=np.eye(3,dtype=np.float32)[np.full(n,e)];x=np.concatenate([mol,frag,(desc[:,None,:]*one[:,:,None]).reshape(n,-1),one],axis=1)
            prob=torch.sigmoid(model(torch.tensor(x,device='cuda',dtype=torch.float32))-np.log(pw)).cpu().numpy().astype(float)
            observed=query[energy];matched,_=matches(features['mass'],observed)
            scores.append(float(np.dot(prob,matched)/(np.sqrt(np.square(prob).sum()*max(1,len(observed))))))
        all_scores.append(float(np.mean(scores)))
    return float(np.mean(all_scores)),all_scores

def main():
    started=time.monotonic();payload=Path(sys.argv[1]).resolve();root=Path(sys.argv[2]).resolve();torch.set_num_threads(1)
    assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False;models=[];weights=[]
    for seed in [27011,27012,27013]:
        ck=torch.load(payload/f'r28_full_{seed}.pt',map_location='cpu',weights_only=True);assert ck['kind']=='full'
        model=Presence(ck['input_dim'],'full').cuda();model.load_state_dict(ck['state_dict']);model.eval();models.append(model);weights.append(ck['pos_weight'])
    queries=pd.read_parquet(payload/'queries.parquet');base=pd.read_csv(root/'r10_baseline_0479.csv',dtype=str,keep_default_na=False)
    assert len(base)==12 and set(base.molecule_id)==set(queries.molecule_id)
    rows=[];outputs=[];cache={};changed=0;unsupported=0
    for record in base.itertuples(index=False):
        q={}
        for r in queries[queries.molecule_id==record.molecule_id].itertuples(index=False):
            assert r.adduct=='[M+H]+' and len(r.collision_energy_ev)==1;energy=int(r.collision_energy_ev[0]);assert energy not in q
            q[energy]=clean(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
        assert set(q)=={20,40,60};smiles=record.smiles.split(';');formulas=[];scores=[];support=[]
        for rank,smi in enumerate(smiles,1):
            if smi not in cache:cache[smi]=candidate(smi)
            f=cache[smi];ok=bool(f['supported']);m=Chem.MolFromSmiles(smi);formula=rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            score,individual=score_feature(f,models,weights,q) if ok else (None,[]);unsupported+=not ok
            formulas.append(formula);scores.append(score if ok else np.nan);support.append(ok)
            rows.append(dict(molecule_id=record.molecule_id,smiles=smi,baseline_rank=rank,formula=formula,r28_score=score,seed_scores=individual,
                supported=ok,reason=f.get('reason'),retained_ions=f.get('retained_ions'),theoretical_ions=f.get('theoretical_ions')))
        ordered=fuse(smiles,formulas,scores,support);changed+=ordered!=smiles;outputs.append(dict(molecule_id=record.molecule_id,smiles=';'.join(ordered)))
    pd.DataFrame(rows).to_parquet(root/'r29_student_scores.parquet',index=False);pd.DataFrame(outputs).to_csv(root/'r29_benchmark_reranked.csv',index=False)
    result=dict(status='TECHNICAL_SMOKE_COMPLETE',queries=12,candidate_rows=len(rows),unsupported_candidate_rows=int(unsupported),changed_lists=int(changed),
        seconds=time.monotonic()-started,confirmation_read=False,answers_scored=False,competition_submission=False,
        warning='Development integration only; no claim of full-pipeline generalization or leaderboard improvement')
    (root/'r29_student_receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
