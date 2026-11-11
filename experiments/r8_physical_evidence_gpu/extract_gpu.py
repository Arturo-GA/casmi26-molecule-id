"""GPU mass matching, then label-free within-formula evidence on one CPU thread."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;R6=HERE.parent/'r6_multiview_transfer_gpu';CACHE=HERE/'cache';UP=HERE/'upload'
START=time.monotonic();H=1.00782503207;PROTON=H-.00054857990
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    torch.set_num_threads(1);assert torch.cuda.is_available(),'Explicit GPU requested; no slow CPU fallback'
    torch.cuda.set_per_process_memory_fraction(.6);device=torch.device('cuda');UP.mkdir(exist_ok=True)
    if (UP/'r8_manifest.json').exists():raise RuntimeError('Already frozen R8 inputs')
    pin=json.loads((CACHE/'fragments_ready.json').read_text());assert sha(CACHE/'fragments.npz')==pin['fragments_sha256']
    with np.load(CACHE/'fragments.npz') as a:frags={k:a[k] for k in a.files}
    with np.load(R6/'upload/arrays.npz') as a:
        spec=a['spectra'];meta=a['metadata'];views=a['view_valid'];offsets=a['offsets'];cids=a['cand_ids']
    molecules=json.loads((R6/'upload/molecules.json').read_text());panel=json.loads((R6/'upload/panel.json').read_text())
    _,formulas=np.unique([r['formula'] for r in molecules],return_inverse=True)
    qids=np.repeat(np.arange(len(panel)),np.diff(offsets));n=len(cids)
    phase=np.lib.format.open_memmap(CACHE/'phase.npy',mode='w+',dtype=np.float32,shape=(n,4,16))
    h1=np.lib.format.open_memmap(CACHE/'one_hits.npy',mode='w+',dtype=np.uint8,shape=(n,4,16))
    h2=np.lib.format.open_memmap(CACHE/'two_hits.npy',mode='w+',dtype=np.uint8,shape=(n,4,16))
    mz=torch.tensor(spec[:,:,:,0],device=device,dtype=torch.float64)*1000
    intensity=torch.tensor(spec[:,:,:,2],device=device,dtype=torch.float64).square()
    usable=(intensity>0)&torch.tensor(views,device=device)[:,:,None]
    metadata=torch.tensor(meta,device=device);precursor=metadata[:,:,0].double()*1000
    carrier1=torch.where(metadata[:,:,8]>0,torch.full_like(precursor,-PROTON),torch.full_like(precursor,PROTON))
    carrier2=torch.where(metadata[:,:,9]>0,22.989218,torch.where(metadata[:,:,10]>0,18.033823,carrier1)).double()
    carriers=torch.stack([carrier1,carrier2],-1);shifts=torch.arange(-2,4,device=device,dtype=torch.float64)*H
    tables={}
    for name in ('one','two'):
        table=torch.tensor(frags[name],device=device,dtype=torch.float64)
        off=torch.tensor(frags[name+'_offsets'],device=device);width=int(np.diff(frags[name+'_offsets']).max())
        tables[name]=(table,off,torch.arange(max(1,width),device=device))
    def matching(name,mids,query,tolerance):
        table,off,columns=tables[name];start=off[mids];length=off[mids+1]-start
        index=start[:,None]+columns[None,:];valid=columns[None,:]<length[:,None]
        bins=table[index.clamp_max(len(table)-1)].masked_fill(~valid,float('inf')).contiguous()
        lo=torch.searchsorted(bins,(query-tolerance).contiguous(),right=False)
        hi=torch.searchsorted(bins,(query+tolerance).contiguous(),right=True)
        return (hi>lo).reshape(len(mids),4,128,12).any(-1)
    checked=0
    for start in range(0,n,256):
        end=min(n,start+256);mi=torch.tensor(cids[start:end],device=device,dtype=torch.long);qi=torch.tensor(qids[start:end],device=device)
        x=mz[qi];it=intensity[qi];valid=usable[qi];tol=torch.maximum(torch.full_like(x,.005),x*5e-6)
        neutral=x[:,:,:,None,None]-carriers[qi,:,None,:,None]-shifts[None,None,None,None,:]
        query=neutral.reshape(len(mi),-1);tolerance=tol[:,:,:,None].expand(-1,-1,-1,12).reshape(len(mi),-1)
        one=matching('one',mi,query,tolerance)&valid;two=matching('two',mi,query,tolerance)&valid&~one;any_hit=one|two
        null=torch.zeros_like(x)
        for shift in (.371,-.413):
            hit=(matching('one',mi,query+shift,tolerance)|matching('two',mi,query+shift,tolerance))&valid
            null+=hit*.5
        linear=it/it.sum(-1,keepdim=True).clamp_min(1e-12);sqrt=it.sqrt();sqrt=sqrt/sqrt.sum(-1,keepdim=True).clamp_min(1e-12)
        mass=linear*x/precursor[qi,:,None].clamp_min(1)
        count=valid.sum(-1).clamp_min(1)
        features=torch.stack([(one*linear).sum(-1),(two*linear).sum(-1),(one*sqrt).sum(-1),(two*sqrt).sum(-1),
            one.sum(-1)/count,two.sum(-1)/count,(one*mass).sum(-1),(two*mass).sum(-1)],-1)
        phase[start:end,:,:8]=features.cpu().numpy();phase[start:end,:,11]=(null*linear).sum(-1).cpu().numpy()
        phase[start:end,:,12]=((any_hit.to(null.dtype)-null)*linear).sum(-1).cpu().numpy()
        one_cpu=one.cpu().numpy();two_cpu=two.cpu().numpy()
        h1[start:end]=np.packbits(one_cpu,axis=-1);h2[start:end]=np.packbits(two_cpu,axis=-1)
        if start==0:
            # Independent CPU searchsorted on real candidates/views, same float64 masses.
            for j in range(8):
                molecule=cids[j];qid=qids[j];hits={}
                for level in ('one','two'):
                    a,b=frags[level+'_offsets'][molecule:molecule+2];table=frags[level][a:b];rows=[]
                    for v in range(4):
                        xx=spec[qid,v,:,0].astype(np.float64)*1000
                        c1=-PROTON if meta[qid,v,8]>0 else PROTON
                        c2=22.989218 if meta[qid,v,9]>0 else 18.033823 if meta[qid,v,10]>0 else c1
                        q=xx[:,None,None]-np.array([c1,c2])[None,:,None]-np.arange(-2,4)[None,None,:]*H
                        t=np.maximum(.005,xx*5e-6)[:,None,None]
                        hit=(np.searchsorted(table,q+t,side='right')>np.searchsorted(table,q-t,side='left')).any((1,2))
                        rows.append(hit&(spec[qid,v,:,2]>0)&views[qid,v])
                    hits[level]=np.stack(rows)
                np.testing.assert_array_equal(hits['one'],one_cpu[j]);np.testing.assert_array_equal(hits['two']&~hits['one'],two_cpu[j]);checked+=4*128*2
        if start%128000==0:log(f'GPU matched {end}/{n}; memory {torch.cuda.max_memory_allocated()/1024**3:.2f}GiB')
    phase.flush();h1.flush();h2.flush()
    peak_memory=torch.cuda.max_memory_allocated()/1024**3
    del mz,intensity,usable,metadata,precursor,carriers,carrier1,carrier2,tables
    torch.cuda.empty_cache();log('GPU matching complete; aggregating differential evidence CPU1thread')
    shuffle=np.arange(n,dtype=np.int32);rng=np.random.default_rng(8843)
    for i in range(len(panel)):
        lo,hi=offsets[i:i+2];one=np.unpackbits(h1[lo:hi],axis=-1).astype(bool);two=np.unpackbits(h2[lo:hi],axis=-1).astype(bool);hit=one|two
        it=spec[i,:,:,2].astype(np.float64)**2;linear=it/np.maximum(1e-12,it.sum(-1,keepdims=True));shared=np.zeros((4,128),bool)
        for v in range(4):
            if not views[i,v]:continue
            ad=int(meta[i,v,7:].argmax());other=[]
            for w in range(4):
                if w!=v and views[i,w] and int(meta[i,w,7:].argmax())==ad:
                    other.extend((spec[i,w,spec[i,w,:,2]>0,0].astype(np.float64)*1000).tolist())
            if other:
                other=np.sort(other);x=spec[i,v,:,0].astype(np.float64)*1000;t=np.maximum(.005,x*5e-6)
                shared[v]=(np.searchsorted(other,x+t,'right')>np.searchsorted(other,x-t,'left'))&(spec[i,v,:,2]>0)
        for group in np.unique(formulas[cids[lo:hi]]):
            ix=np.flatnonzero(formulas[cids[lo:hi]]==group);size=len(ix)
            count=hit[ix].sum(0);one_count=one[ix].sum(0)
            rarity=np.log((size+1)/(count+1))/np.log(size+1) if size>1 else np.zeros_like(count,dtype=float)
            one_rarity=np.log((size+1)/(one_count+1))/np.log(size+1) if size>1 else np.zeros_like(count,dtype=float)
            target=lo+ix
            phase[target,:,8]=(hit[ix]*linear*rarity).sum(-1)
            phase[target,:,9]=(hit[ix]*linear*(count==1)*(size>1)).sum(-1)
            phase[target,:,10]=(one[ix]*linear*one_rarity).sum(-1)
            phase[target,:,13]=((~hit[ix])*(count>0)*linear*rarity).sum(-1)
            phase[target,:,14]=(hit[ix]*linear*shared).sum(-1)
            phase[target,:,15]=(one[ix]*linear*one_rarity*(~shared)).sum(-1)
            shuffle[target]=rng.permutation(target)
        if (i+1)%5000==0:log(f'Differential queries {i+1}/{len(panel)}')
    phase.flush();assert np.isfinite(phase).all()
    for i in range(len(panel)):
        lo,hi=offsets[i:i+2];assert ((shuffle[lo:hi]>=lo)&(shuffle[lo:hi]<hi)).all()
        np.testing.assert_array_equal(formulas[cids[lo:hi]],formulas[cids[shuffle[lo:hi]]])
    np.savez_compressed(UP/'physical.npz',phase=np.asarray(phase,dtype=np.float16),structure=frags['structure'],shuffle=shuffle)
    (UP/'PROTOCOL.txt').write_bytes((HERE/'PROTOCOL.txt').read_bytes())
    (UP/'r6_frozen.py').write_bytes((R6/'kernel.py').read_bytes())
    weights={r['filename']:r['sha256'] for r in json.loads((R6/'checkpoint_audit.json').read_text())['models'] if r['filename'].startswith('model_late_')}
    manifest=dict(experiment='R8-PHYSICAL-EVIDENCE',r6_manifest_sha256=sha(R6/'upload/input_manifest.json'),weights=weights,
        files={name:sha(UP/name) for name in ('physical.npz','PROTOCOL.txt','r6_frozen.py')},
        cpu_gpu_verified_boolean_matches=checked,queries=len(panel),candidate_rows=n,unsupported_molecules=pin['unsupported'],
        local_gpu=torch.cuda.get_device_name(),peak_gpu_memory_gib=peak_memory,elapsed_seconds=time.monotonic()-START,
        labels_used_for_feature_extraction=False,reused_test_exploratory=True,
        source_hashes={name:sha(HERE/name) for name in ('extract_gpu.py','prepare_fragments.py')})
    (UP/'r8_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (UP/'dataset-metadata.json').write_text(json.dumps(dict(id='jarturo/casmi26-r8-physical-evidence-inputs',title='CASMI26 R8 Physical Evidence Private Inputs',licenses=[dict(name='other')]),indent=2),encoding='utf-8')
    (HERE/'feature_audit.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');log('COMPLETE '+json.dumps(manifest))
if __name__=='__main__':main()
