"""Label-free R21P1 feature extraction on a supplied query file and frozen lists."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,collections,csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
def main():
    p=argparse.ArgumentParser();p.add_argument('--queries',required=True);p.add_argument('--baseline',required=True);p.add_argument('--work',required=True);p.add_argument('--engine',required=True);p.add_argument('--library');args=p.parse_args()
    work=Path(args.work).resolve();work.mkdir(parents=True,exist_ok=True);os.environ['R21_WORK']=str(work);sys.path.insert(0,str(Path(args.engine).resolve()))
    from common import save,sha,V,P,AD
    from prepare import choose
    from graph_fragments import fragments
    from gpu_features import Data,setup,score,FEATURES
    start=time.monotonic();raw=collections.defaultdict(list)
    for r in pq.read_table(args.queries,use_threads=False).to_pylist():raw[str(r['molecule_id'])].append(r)
    with open(args.baseline,encoding='utf-8',newline='') as f:base=list(csv.DictReader(f))
    ids=[r['molecule_id'] for r in base];pools=[[s for s in r['smiles'].split(';') if s] for r in base];assert len(ids)==len(set(ids)) and all(len(ss)<=25 for ss in pools)
    smiles=sorted({s for ss in pools for s in ss});by={s:i for i,s in enumerate(smiles)};lib=collections.defaultdict(float)
    if args.library:
        for r in pq.read_table(args.library,columns=['molecule_id','library_max'],use_threads=False).to_pylist():lib[str(r['molecule_id'])]=max(lib[str(r['molecule_id'])],float(r['library_max']))
    a={k:np.zeros((len(ids),V,P),np.float64) for k in ('mz','weights','amplitude')};a.update(precursor=np.zeros((len(ids),V)),adduct=np.full((len(ids),V),-1,np.int16),energy=np.full((len(ids),V),np.nan),valid=np.zeros((len(ids),V),bool),comparable=np.zeros((len(ids),V,V),bool))
    queries=[];pqids=[];pcids=[];offsets=[0]
    for qi,(mid,ss) in enumerate(zip(ids,pools)):
        views=choose(raw.get(mid,[]))
        for vi,v in enumerate(views):
            n=len(v['mz'])
            for k in ('mz','weights','amplitude'):a[k][qi,vi,:n]=v[k]
            a['precursor'][qi,vi]=v['precursor'];a['adduct'][qi,vi]=list(AD).index(v['adduct']);a['valid'][qi,vi]=True
            if v['energy'] is not None:a['energy'][qi,vi]=v['energy']
        for vi,v in enumerate(views):
            for vj,z in enumerate(views):a['comparable'][qi,vi,vj]=vi!=vj and (v['adduct']!=z['adduct'] or (v['energy'] is not None and z['energy'] is not None and abs(v['energy']-z['energy'])>=5))
        pqids.extend([qi]*len(ss));pcids.extend(by[s] for s in ss);offsets.append(len(pcids))
        queries.append(dict(molecule_id=mid,id=mid,smiles=ss,protected=lib[mid]>=.9 or not views,library_max=lib[mid],views=views))
    a.update(pair_q=np.array(pqids,np.int32),pair_c=np.array(pcids,np.int32),offsets=np.array(offsets,np.int64));(work/'inputs').mkdir(exist_ok=True)
    np.savez_compressed(work/'inputs/queries.npz',**a);save(work/'inputs/queries.json',queries)
    fm=[];fk=[];fb=[];fc=[];fo=[0];molecules=[]
    for i,s in enumerate(smiles):
        r=fragments(s)
        if r['supported']:
            fm.append(r.pop('fragment_mass'));fk.append(r.pop('fragment_cut'));fb.append(r.pop('fragment_mask'));fc.append(r.pop('control_mask'));fo.append(fo[-1]+len(fm[-1]))
        else:fo.append(fo[-1])
        molecules.append(dict(smiles=s,**r))
        if (i+1)%5000==0:print('R21 fragment graph',i+1,'/',len(smiles),round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(work/'inputs/fragments.npz',mass=np.concatenate(fm),cuts=np.concatenate(fk),mask=np.concatenate(fb),control_mask=np.concatenate(fc),offsets=np.array(fo,np.int64));save(work/'inputs/molecules.json',molecules)
    setup();data=Data();f=np.zeros((data.n,len(FEATURES)));ctrl=np.zeros_like(f)
    for i in range(0,data.n,8):
        ix=np.arange(i,min(i+8,data.n));f[ix],ctrl[ix]=score(data,ix)
        if i and i%4096==0:print('R21 CUDA evidence',i,'/',data.n,round(time.monotonic()-start,1),flush=True)
    out=np.zeros((len(ids),25,12));null=np.zeros_like(out);supported=np.zeros((len(ids),25),bool)
    for qi,q in enumerate(queries):
        lo,hi=offsets[qi:qi+2];n=hi-lo;out[qi,:n]=f[lo:hi];null[qi,:n]=ctrl[lo:hi];supported[qi,:n]=[molecules[c]['supported'] for c in pcids[lo:hi]];q['formulas']=[molecules[c].get('formula','INVALID') for c in pcids[lo:hi]]
    np.savez_compressed(work/'bundle_features.npz',features=out,control=null,supported=supported)
    save(work/'bundle_index.json',queries)
    from metric_key import metric_key
    keys={}
    for i,s in enumerate(smiles):
        keys[s]=metric_key(s)
        if (i+1)%5000==0:print('Metric identity normalization',i+1,'/',len(smiles),flush=True)
    save(work/'candidate_keys.json',keys)
    report=dict(status='PASS',queries=len(ids),pairs=data.n,unique_structures=len(smiles),fragments=int(fo[-1]),unsupported_candidates=sum(not m['supported'] for m in molecules),assignment_truncated_pairs=int((f[:,8]>0).sum()),window_truncated_pairs=int((f[:,9]>0).sum()),seconds=time.monotonic()-start,labels_read=False,hashes={name:sha(work/name) for name in ['bundle_features.npz','bundle_index.json','candidate_keys.json']})
    save(work/'feature_audit.json',report);print('R21 FEATURES COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':main()
