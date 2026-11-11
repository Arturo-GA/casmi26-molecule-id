"""Compare representation ceilings and observed discriminative-bit margins."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import json,time,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
H=Path(__file__).resolve().parent;R=H.parents[1]
def exp(name):return R/'experiments'/name
R32=exp('r32_representation_foundation');R34=exp('r34_structural_finetuning');R35=exp('r35_open_retrieval');R36=exp('r36_composition_reranking');R37=exp('r37_strong_base_transfer');R39=exp('r39_condition_dropout')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def loadz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def metric(scores,i):
    if i<0:return (0.,0.,0.)
    before=int((scores>scores[i]+1e-6).sum());ties=int((abs(scores-scores[i])<=1e-6).sum())
    ranks=np.arange(before+1,before+ties+1,dtype=float)
    return (float(np.where(ranks<=25,1/ranks,0).mean()),float((ranks==1).mean()),float((ranks<=25).mean()))
def groupmax(values,inverse,n):
    out=np.full(n,-np.inf);np.maximum.at(out,inverse,values);return out
def rowdiag(q,key,formula,truefp,repbits,repkeys,repformulas,logits,scores=None,meta=None):
    keys,inv=np.unique(repkeys,return_inverse=True);ix=np.flatnonzero(keys==key);target=int(ix[0]) if len(ix) else -1
    x=np.unpackbits(repbits,axis=1).astype(np.float64);y=np.unpackbits(truefp).astype(np.float64)
    scores=x@np.asarray(logits,float) if scores is None else np.asarray(scores,float)
    values=groupmax(scores,inv,len(keys));pmrr,ptop,pr25=metric(values,target)
    mismatch=np.sum(abs(x-y),axis=1);oracle=groupmax(-mismatch,inv,len(keys));omrr,otop,or25=metric(oracle,target)
    result=dict(query=q,key=key,n_candidates=len(keys),present=target>=0,mrr25=pmrr,top1=ptop,recall25=pr25,
        oracle_fp_mrr25=omrr,oracle_fp_top1=otop,true_fp_exact=bool(target>=0 and oracle[target]==0),
        indistinguishable_identities=int((oracle==0).sum()),**(meta or {}))
    same=np.asarray(repformulas)==formula
    samekeys=np.unique(repkeys[same]);result['same_formula_candidates']=len(samekeys)
    if target>=0 and same.any():
        k2,iv2=np.unique(repkeys[same],return_inverse=True);hit=np.flatnonzero(k2==key)
        vm=groupmax(scores[same],iv2,len(k2));cm,ct,cr=metric(vm,int(hit[0]) if len(hit) else -1)
        result.update(conditional_mrr25=cm,conditional_top1=ct)
    else:result.update(conditional_mrr25=0.,conditional_top1=0.)
    rival=np.flatnonzero(same&(repkeys!=key))
    result['isomer_rival_present']=bool(len(rival))
    if len(rival):
        intersection=x[rival]@y;union=x[rival].sum(1)+y.sum()-intersection
        sim=intersection/np.maximum(union,1)
        # Two independently defined rival choices; both descriptive, not selectable inference arms.
        choices={'nearest':rival[np.lexsort((rival,-sim))[0]],'neural_leader':rival[np.lexsort((rival,-scores[rival]))[0]]}
        result['nearest_tanimoto']=float(sim.max())
        wins=[];margins=[]
        for p in rival:
            delta=y-x[p];margin=float(delta@logits)
            wins.append(float(margin>1e-6)+.5*float(abs(margin)<=1e-6));margins.append(margin)
        result['mean_isomer_pair_win']=float(np.mean(wins))
        for name,p in choices.items():
            delta=y-x[p];diff=delta!=0;margin=float(delta@logits)
            correct=(np.asarray(logits)[diff]*delta[diff])
            result.update({name+'_different_bits':int(diff.sum()),name+'_margin':margin,
              name+'_win':float(margin>1e-6)+.5*float(abs(margin)<=1e-6),
              name+'_bit_accuracy':float(((correct>0)+.5*(correct==0)).mean()) if diff.any() else None,
              name+'_positive_bits':int((delta>0).sum()),name+'_negative_bits':int((delta<0).sum())})
    return result
def summarize(df):
    cols=['mrr25','top1','recall25','oracle_fp_mrr25','oracle_fp_top1','conditional_mrr25','conditional_top1',
          'mean_isomer_pair_win','nearest_win','nearest_bit_accuracy','neural_leader_bit_accuracy']
    result=dict(n=len(df),present=int(df.present.sum()),true_fp_exact=int(df.true_fp_exact.sum()),
       fingerprint_tied_queries=int((df.indistinguishable_identities>1).sum()),
       candidate_median=float(df.n_candidates.median()),same_formula_median=float(df.same_formula_candidates.median()),
       with_isomer_rival=int(df.isomer_rival_present.sum()),
       metrics={c:float(df[c].mean()) if c in df and df[c].notna().any() else None for c in cols})
    both=df[df.isomer_rival_present & df.present]
    result['with_answer_and_isomers']={c:float(both[c].mean()) if c in both and both[c].notna().any() else None for c in cols}
    result['nearest_tanimoto_median']=float(both.nearest_tanimoto.median()) if len(both) else None
    result['nearest_bits_median']=float(both.nearest_different_bits.median()) if len(both) else None
    return result
def main():
    start=time.monotonic();assert not (H/'RESULTS.json').exists()
    save(H/'state.json',dict(status='RUNNING',pid=os.getpid(),utc=utc()))
    names=[R32/'data/training_identities.parquet',R32/'data/fingerprints_train.npy',R34/'inputs/development_ids.npy',
      R34/'evaluation/development/best_internal_pretrained_logits.npy',R35/'catalogue/representations.parquet',R35/'catalogue/fingerprints.npy',
      R36/'features/development.npz',R37/'inputs/candidate_pools.json',R37/'inputs/representations.parquet',R37/'inputs/fingerprints.npy',
      R37/'predictions/pretrained_query_logits.npy',R39/'predictions/condition_dropout_original.npy',
      R39/'predictions/condition_dropout_external_query.npy',exp('r10_r8_confirmation_0479_gpu')/'upload/labels.json',H/'PROTOCOL.txt',Path(__file__)]
    assert all(p.exists() for p in names),[str(p) for p in names if not p.exists()]
    save(H/'INPUT_FREEZE.json',dict(utc=utc(),files={p.relative_to(R).as_posix():sha(p) for p in names},labels_already_observed=True))
    ids=pd.read_parquet(names[0]);truefps=np.load(names[1],mmap_mode='r');dids=np.load(names[2]);features=loadz(names[6])
    table=pd.read_parquet(names[4]);packed=np.load(names[5],mmap_mode='r');keys=np.array(read(R35/'ranking/identity_keys.json'))
    unique=np.unique(features['rep_ids']);formulas={}
    for j,i in enumerate(unique):
        m=Chem.MolFromSmiles(table.iloc[int(i)].smiles);assert m is not None
        formulas[int(i)]=rdMolDescriptors.CalcMolFormula(m)
        if (j+1)%25000==0:print('FORMULAS',j+1,len(unique),flush=True)
    save(H/'formula_cache.json',formulas)
    qlogits={'R34':np.load(names[3],mmap_mode='r'),'R39':np.load(names[11],mmap_mode='r')}
    records=[]
    for q,i in enumerate(dids):
        lo,hi=features['offsets'][q:q+2];rr=features['rep_ids'][lo:hi];rk=keys[features['keys'][lo:hi]];rf=np.array([formulas[int(r)] for r in rr])
        for arm,logit in qlogits.items():
            row=rowdiag(q,ids.iloc[i].key,ids.iloc[i].formula,truefps[i],packed[rr],rk,rf,logit[q],
                scores=features['fp'][lo:hi] if arm=='R34' else None,meta=dict(arm=arm,panel='own_observed',scaffold=ids.iloc[i].scaffold_group))
            records.append(row)
        if (q+1)%512==0:print('OWN_QUERIES',q+1,flush=True)
    own=pd.DataFrame(records);own.to_parquet(H/'own_per_query.parquet',index=False)
    pools=read(names[7]);reps=pd.read_parquet(names[8]);pf=np.load(names[9]);labs={v['molecule_id']:v for v in read(names[13])}
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    el={'R34':np.load(names[10],mmap_mode='r'),'R39':np.load(names[12],mmap_mode='r')};records=[]
    for q,pool in enumerate(pools):
        label=labs[pool['molecule_id']];m=Chem.MolFromSmiles(label['smiles']);Chem.RemoveStereochemistry(m)
        bits=np.packbits(gen.GetFingerprintAsNumPy(m));rr=np.array(sorted({r for i in pool['identities'] for r in i['representations']}))
        rk=reps.key.to_numpy()[rr];rf=reps.formula.to_numpy()[rr]
        for arm,logit in el.items():
            records.append(rowdiag(q,label['key'],label['formula'],bits,pf[rr],rk,rf,logit[q],
                meta=dict(arm=arm,panel='external_observed',split=label['split'],scaffold=label['scaffold'])))
    ext=pd.DataFrame(records);ext.to_parquet(H/'external_per_query.parquet',index=False)
    output=dict(status='COMPLETE_DIAGNOSTIC',utc=utc(),seconds=time.monotonic()-start,
       observed_only=True,sealed_reserves_read=False,formula_cache_representations=len(unique),
       own={a:summarize(own[own.arm==a]) for a in qlogits},
       external={a:summarize(ext[(ext.arm==a)&(ext.split=='confirmation')]) for a in el},
       external_all512={a:summarize(ext[ext.arm==a]) for a in el},
       notes=['True fingerprint/formula are oracles for diagnosis, never inference inputs.',
       'Rows with missing true identity remain zero; no injection of answer.',
       'Nearest and neural-leader bit analysis are descriptive, not frozen deployment decisions.',
       'Pair wins average within each query before aggregation; aliases may contribute repeated representations.',
       'Solo external score analysis includes all decoded representations, not full base fusion; unsupported representations are reported via true_fp_exact.'])
    save(H/'RESULTS.json',output);save(H/'state.json',dict(status='COMPLETE',active_process=False,pid=None,utc=utc()))
    print(json.dumps(output,indent=2),flush=True)
if __name__=='__main__':main()
