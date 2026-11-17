"""Fixed hard negatives, association control, complete bank and exact cosine."""
import time
CPU0=time.process_time();WALL0=time.monotonic()
import argparse,collections as C,hashlib,itertools,json,os,threading
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import HERE,DATA,SEED,Inputs,GATE,sha,save,read,controls,limits_module,metadata_block,hash_sample,validate_gate
CPU_LIMIT=600.
def guard():
    if time.process_time()-CPU0>=CPU_LIMIT-30:raise TimeoutError('Preflight/cosine CPU budget')
def watchdog(done):
    while not done.wait(.1):
        if time.process_time()-CPU0>=CPU_LIMIT-10:
            save(HERE/'PREFLIGHT_WATCHDOG.json',{'status':'INCOMPLETE','cpu_seconds':time.process_time()-CPU0,'pid':os.getpid()});os._exit(124)
def cosine(mq,iq,kq,mr,ir,kr,pq,pr):
    mq,iq=mq[kq],iq[kq];mr,ir=mr[kr],ir[kr]
    if not len(mq) or not len(mr):return 0.
    delta=mq[:,None]-mr[None,:];tol=np.maximum(.01,np.maximum(mq[:,None],mr[None,:])*1e-5)
    valid=(np.abs(delta)<=tol)|(np.abs(delta-(pq-pr))<=tol)
    weights=np.sqrt(iq[:,None]*ir[None,:])*valid
    a,b=linear_sum_assignment(weights,maximize=True);answer=float(weights[a,b].sum())
    assert -.00001<=answer<=1.00001;return min(1.,max(0.,answer))
def score_view(inputs,q,r):
    return cosine(inputs.mz[q],inputs.intensity[q],inputs.mask[q],inputs.mz[r],inputs.intensity[r],inputs.mask[r],inputs.precursor[q],inputs.precursor[r])
def examples(inputs):
    with np.load(inputs.bundle/'train_labels.npz',allow_pickle=False) as z:
        positives=z['positive_pairs'];pair_component=z['pair_component'];offsets=z['core_offsets'];core_ids=z['core_ids']
    assert positives.ndim==2 and positives.shape[1]==2 and len(pair_component)==len(positives)
    assert len(offsets)==len(positives)+1 and offsets[0]==0 and offsets[-1]==len(core_ids) and (np.diff(offsets)>=0).all()
    all_positive={tuple(sorted(map(int,p))) for p in positives};assert len(all_positive)==len(positives)
    cores={tuple(sorted(map(int,p))):set(map(int,core_ids[offsets[i]:offsets[i+1]])) for i,p in enumerate(positives)}
    for (a,b),component in zip(positives,pair_component):
        assert a!=b and inputs.split[a]==inputs.split[b]==0 and inputs.component[a]==inputs.component[b]==component
    examples={};supported=set();counts=C.Counter()
    for a,b in sorted(all_positive):
        guard()
        for acq in sorted(inputs.by_identity[a]&inputs.by_identity[b]):
            counts['positive_acquisition_contexts']+=1
            pa,pb=inputs.mean_precursor[a,acq],inputs.mean_precursor[b,acq]
            block=metadata_block(inputs,a,b,acq);ids=inputs.train_by_acq[acq]
            pm=np.asarray([inputs.mean_precursor[int(c),acq] for c in ids])
            eligible=(np.floor((pa+pm)/40)==block[1])&(np.floor(np.abs(pa-pm)/5)==block[2])&(ids!=a)&(ids!=b)
            candidates=[int(c) for c in ids[eligible] if tuple(sorted((a,int(c)))) not in all_positive]
            candidates.sort(key=lambda c:(abs(abs(inputs.mean_precursor[c,acq]-pa)-abs(pb-pa)),abs(inputs.mean_precursor[c,acq]-pb),hashlib.sha256(f'TS03-negative|{a}|{b}|{acq}|{c}'.encode()).digest()))
            if len(candidates)<4:counts['contexts_without_four_hard_negatives']+=1;continue
            supported.add((a,b));examples[(a,b,acq)]=True
            for c in candidates[:4]:
                left,right=sorted((a,c));assert (left,right) not in all_positive
                assert metadata_block(inputs,left,right,acq)==block
                old=examples.setdefault((left,right,acq),False);assert old is False
    ordered=sorted(examples);left=np.asarray([r[0] for r in ordered],np.int32);right=np.asarray([r[1] for r in ordered],np.int32)
    acquisition=np.asarray([r[2] for r in ordered],np.int32);label=np.asarray([examples[r] for r in ordered],bool)
    used_cores=set().union(*(cores[p] for p in supported)) if supported else set()
    assert all(tuple(sorted((int(a),int(b)))) not in all_positive for a,b,y in zip(left,right,label) if not y)
    blocks=C.defaultdict(list)
    for i,(a,b,acq) in enumerate(ordered):blocks[metadata_block(inputs,a,b,acq)].append(i)
    rng=np.random.default_rng(SEED);altered=label.copy();changed_blocks=0
    for key,indices in sorted(blocks.items()):
        index=np.asarray(indices);altered[index]=label[index[rng.permutation(len(index))]]
        assert altered[index].sum()==label[index].sum()
        changed_blocks+=bool(np.any(altered[index]!=label[index]))
    flips_positive=int(np.sum(label&~altered));flips_negative=int(np.sum(~label&altered));assert flips_positive==flips_negative
    count_positive=int(label.sum());association_pass=flips_positive>=100 and flips_positive*2>=count_positive
    summary={'examples':len(label),'positive_examples':count_positive,'negative_examples':int((~label).sum()),
             'positive_identity_pairs_used':len(supported),'certified_core_ids_used':len(used_cores),
             'metadata_blocks':len(blocks),'changed_label_blocks':changed_blocks,'positive_labels_changed':flips_positive,
             'negative_labels_changed':flips_negative,'positive_label_change_fraction':flips_positive/max(1,count_positive),
             'all_label_change_fraction':float(np.mean(label!=altered)) if len(label) else 0.,'association_control_pass':association_pass,
             'hard_negative_gate_pass':len(supported)>=300 and len(used_cores)>=50,'counts':dict(counts)}
    np.savez(DATA/'training_examples.npz',left=left,right=right,acquisition=acquisition,label=label,altered_label=altered)
    return summary
def make_bank(inputs):
    m=0;v=0;counts=C.Counter()
    for q,r in inputs.bank_rows():
        guard();m+=1;counts[q]+=1
        for acq in inputs.by_identity[q]&inputs.by_identity[r]:v+=len(inputs.node_views[q,acq])*len(inputs.node_views[r,acq])
    assert len(counts)==len(inputs.queries) and min(counts.values())>=26
    estimated_bytes=m*80+v*24+inputs.mz.nbytes+inputs.intensity.nbytes+inputs.mask.nbytes
    assert estimated_bytes<1.2*1024**3,'Full bank metadata exceeds predeclared memory allowance'
    arrays={}
    for name,n in [('bank_q',m),('bank_r',m),('view_q',v),('view_r',v),('view_row',v),('view_acquisition',v),('view_adduct',v)]:
        arrays[name]=np.lib.format.open_memmap(DATA/(name+'.npy'),mode='w+',dtype=np.int32,shape=(n,))
    row=0;position=0
    for q,r in inputs.bank_rows():
        guard();arrays['bank_q'][row]=q;arrays['bank_r'][row]=r
        for left,right,acq,adduct in inputs.views_for_pair(q,r):
            for name,value in [('view_q',left),('view_r',right),('view_row',row),('view_acquisition',acq),('view_adduct',adduct)]:arrays[name][position]=value
            position+=1
        row+=1
    assert row==m and position==v
    for a in arrays.values():a.flush()
    return arrays,{'evaluation_queries':len(inputs.queries),'total_heldout_queries':int(np.sum((inputs.split==1)&(inputs.role==2))),
                   'total_heldout_anchors':len(inputs.anchors),'complete_bank_identity_pairs':m,'compatible_view_pairs':v,
                   'candidate_count_min':min(counts.values()),'candidate_count_max':max(counts.values()),
                   'estimated_metadata_bytes':estimated_bytes}
def main(bundle):
    control=controls();DATA.mkdir(exist_ok=True);assert not (HERE/'PREFLIGHT_FREEZE.json').exists()
    done=threading.Event();threading.Thread(target=watchdog,args=(done,),daemon=True).start()
    gate,manifest=validate_gate(bundle)
    frozen={'before_bundle_values':True,'bundle_path':str(Path(bundle).resolve()),'bundle_manifest_sha256':sha(Path(bundle)/'bundle_manifest.json'),
            'data_gate_sha256':sha(GATE),'code_sha256':sha(__file__),'common_sha256':sha(HERE/'common.py'),
            'model_sha256':sha(HERE/'model.py'),'protocol_sha256':sha(HERE/'MODEL_PROTOCOL.txt'),
            'cpu_cap_seconds':CPU_LIMIT,'controls':control,'heldout_labels_opened':False,'pid':os.getpid()}
    save(HERE/'PREFLIGHT_FREEZE.json',frozen);inputs=Inputs(bundle)
    state={'status':'INCOMPLETE','training_run':False,'gpu_used':False,'heldout_labels_opened':False}
    try:
        train=examples(inputs);state['training_data']=train
        if not train['hard_negative_gate_pass']:state['status']='DATA_INSUFFICIENT_HARD_NEGATIVES'
        elif not train['association_control_pass']:state['status']='CONTROL_INSUFFICIENT'
        else:
            bank,bank_summary=make_bank(inputs);state['bank']=bank_summary
            sample=hash_sample(len(bank['view_q']));benchmark={};start=time.process_time()
            for i in sample:
                guard();benchmark[int(i)]=score_view(inputs,int(bank['view_q'][i]),int(bank['view_r'][i]))
            elapsed=time.process_time()-start
            projection=elapsed/max(1,len(sample))*len(bank['view_q'])*1.5
            state['cosine_cost']={'timing_views':len(sample),'timing_cpu_seconds':elapsed,'full_bank_cpu_projection_safety1p5':projection,
                                  'sample_indices_sha256':hashlib.sha256(sample.astype('<i8').tobytes()).hexdigest()}
            if time.process_time()-CPU0+projection+90>CPU_LIMIT:state['status']='BUDGET_INFEASIBLE_BEFORE_FIT'
            else:
                m=len(bank['bank_q']);sums=np.zeros(m,float);count=np.zeros(m,np.int32)
                adduct_sums=np.zeros((m,7),float);adduct_count=np.zeros((m,7),np.int32)
                for i,(q,r,row,adduct) in enumerate(zip(bank['view_q'],bank['view_r'],bank['view_row'],bank['view_adduct'])):
                    guard();value=benchmark[i] if i in benchmark else score_view(inputs,int(q),int(r))
                    sums[row]+=value;count[row]+=1;adduct_sums[row,adduct]+=value;adduct_count[row,adduct]+=1
                    if i%10000==0:limits_module().memory()
                assert (count>0).all()
                np.save(DATA/'COSINE_1TO1_scores.npy',(sums/count).astype(np.float32),allow_pickle=False)
                np.save(DATA/'COSINE_1TO1_by_adduct.npy',np.divide(adduct_sums,adduct_count,out=np.full_like(adduct_sums,np.nan),where=adduct_count>0).astype(np.float32),allow_pickle=False)
                np.save(DATA/'bank_adduct_view_counts.npy',adduct_count,allow_pickle=False)
                state['status']='COMPLETE_PREFLIGHT_PASS'
    except Exception as exc:state['error_type']=type(exc).__name__
    state.update(cpu_seconds=time.process_time()-CPU0,wall_seconds=time.monotonic()-WALL0,memory=limits_module().memory(),controls=control,
                 freeze_sha256=sha(HERE/'PREFLIGHT_FREEZE.json'),top96={'mean_retained_intensity_fraction':float(np.mean(inputs.retained_intensity_fraction)),
                 'minimum_retained_intensity_fraction':float(np.min(inputs.retained_intensity_fraction)),
                 'views_peak_censored':int(np.sum(inputs.original_peak_count>96)),'total_views':len(inputs.mz)},
                 artifacts={p.name:sha(p) for p in DATA.iterdir() if p.is_file()})
    assert sha(__file__)==frozen['code_sha256'] and sha(HERE/'common.py')==frozen['common_sha256'] and sha(HERE/'MODEL_PROTOCOL.txt')==frozen['protocol_sha256']
    save(HERE/'PREFLIGHT_SUMMARY.json',state);done.set();print(json.dumps({k:state[k] for k in ('status','cpu_seconds')}),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',required=True);args=parser.parse_args();main(Path(args.bundle))
