"""Internal checkpoint selection and a single final observed-development pass."""
from r34_common import *
from runtime import digest_model
import numpy as np,torch
sys.path.append(str(PROBE))
from metrics import rank_scores

@torch.no_grad()
def evaluate(nets,data,contract,which,tag):
    assert which in ['internal','development','technical'];start=time.monotonic();directory=HERE/'evaluation'/which;directory.mkdir(parents=True,exist_ok=True)
    output=directory/f'{tag}.json';hashes={a:digest_model(n) for a,n in nets.items()}
    if output.exists():
        result=read(output);assert result['model_hashes']==hashes,'Existing evaluation belongs to different weights';return result
    if which=='technical':
        pairs=np.load(HERE/'checks/technical_pairs.npy');ids=np.asarray(data.arrays['molecule'][pairs[:,0]]);bounds=np.array([0,len(ids)])
        negatives=np.load(HERE/'checks/technical_negatives.npy');pools=[[int(q)]+[int(v) for v in row if v>=0] for q,row in zip(ids,negatives)]
    else:
        ids=np.load(HERE/f'inputs/{which}_ids.npy');pairs=np.load(HERE/f'inputs/{which}_pairs.npy');bounds=np.load(HERE/f'inputs/{which}_boundaries.npy')
        pools=read(HERE/f'inputs/{which}_pools.json')
    assert np.array_equal(data.arrays['molecule'][pairs[:,0]],ids)
    maps={};paths={}
    for arm,n in nets.items():
        n.eval();paths[arm]={}
        for kind,width in [('logits',4096),('properties',105)]:
            path=directory/f'{tag}_{arm}_{kind}.npy';tmp=path.with_suffix('.tmp')
            maps[arm,kind]=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(ids),width));paths[arm][kind]=path
    for j,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        b,_=data.batch(pairs[lo:hi].reshape(-1),device='cuda')
        for arm,n in nets.items():
            out=n(b,decode_masked=False);_,logits,props=contract.outputs(out)
            logits=logits.reshape(hi-lo,2,-1).mean(1);props=props.reshape(hi-lo,2,-1).mean(1)
            assert torch.isfinite(logits).all() and torch.isfinite(props).all()
            maps[arm,'logits'][lo:hi]=logits.cpu().numpy();maps[arm,'properties'][lo:hi]=props.cpu().numpy()
        if j and j%128==0:print('EVALUATION_PROGRESS',which,tag,int(hi),flush=True)
    for key in list(maps):maps[key].flush()
    maps.clear()
    for arm,values in paths.items():
        for kind,path in values.items():os.replace(path.with_suffix('.tmp'),path)
    fp=np.unpackbits(contract.fp[ids],axis=1).astype(bool)
    props=(np.log1p(contract.prop[ids])-np.array(contract.stats['property_mean']))/np.array(contract.stats['property_std'])
    eligible=np.array(list(map(len,pools)))>=2;result_arms={};files={}
    for arm,values in paths.items():
        logits=np.load(values['logits'],mmap_mode='r');pred=np.load(values['properties'],mmap_mode='r')
        bce=np.mean(np.logaddexp(0,np.asarray(logits,float))-fp*logits,axis=1)
        brier=((1/(1+np.exp(-np.clip(logits,-60,60)))-fp)**2).mean(1)
        active=np.array(contract.stats['property_active']);error=np.abs(pred[:,active]-props[:,active])
        huber=np.where(error<1,.5*error**2,error-.5).mean(1);rankings=[]
        for q,pool in enumerate(pools):
            true=pool.index(int(ids[q]));bits=np.unpackbits(contract.fp[pool],axis=1).astype(float)
            rankings.append(rank_scores(bits@np.asarray(logits[q],float),true))
        rankings=np.array(rankings)
        per_path=directory/f'{tag}_{arm}_per_identity.npz';np.savez_compressed(per_path,bce=bce,brier=brier,property_huber=huber,ranked=rankings)
        for path in list(values.values())+[per_path]:files[path.relative_to(HERE).as_posix()]=sha(path)
        result_arms[arm]=dict(fp_bce=float(bce.mean()),fp_brier=float(brier.mean()),property_huber=float(huber.mean()),
            conditional_queries=int(eligible.sum()),mrr25=float(rankings[eligible,0].mean()),top1=float(rankings[eligible,1].mean()),top3=float(rankings[eligible,2].mean()))
    result=dict(status='EVALUATED_'+which.upper(),utc=utc(),seconds=time.monotonic()-start,model_hashes=hashes,
        arms=result_arms,files=files,identities=len(ids),formula_oracle_diagnostic=True,answer_in_catalog_by_construction=True,confirmation_access=False)
    save(output,result);print('EVALUATED',which,tag,json.dumps(result_arms),flush=True);return result
