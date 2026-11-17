"""Complete-bank TG02 cosine. Does not load query labels or structures."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import ctypes,hashlib,json,sys,threading,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
QUERIES=ROOT/'experiments/generator_full_development_queries_20261117'
BRIDGE=ROOT/'experiments/generator_deployment_metadata_20261117'
REF=ROOT/'experiments/structural_transform_multiadduct_20261117/data/bundle'
BUNDLE_SHA='29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
QUERY_SHA='ee3f0a810a305cbb08f840f412b1c5f525a0c958cc55a46fb23a03e49310e711'
ACQ_SHA='0437ef93cd63a7e49e2562db6b26f7c3640f551f5ba768bf26ec240abcb952db'
CPU_CAP=1800.;EXPORT_CPU=1.921875;SEED=20261117
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def guard():
    if time.process_time()-CPU0>=CPU_CAP-10:raise TimeoutError('COS retrieval CPU allocation')
def controls():
    sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert k.SetProcessAffinityMask(k.GetCurrentProcess(),2);limits.MEMORY_LIMIT=2*1024**3
    return limits,limits.resource_limits()
def cosine(mq,iq,kq,mr,ir,kr,pq,pr):
    mq,iq=mq[kq],iq[kq];mr,ir=mr[kr],ir[kr]
    if not len(mq) or not len(mr):return 0.
    delta=mq[:,None]-mr[None,:];tol=np.maximum(.01,np.maximum(mq[:,None],mr[None,:])*1e-5)
    valid=(np.abs(delta)<=tol)|(np.abs(delta-(pq-pr))<=tol)
    weights=np.sqrt(iq[:,None]*ir[None,:])*valid
    a,b=linear_sum_assignment(weights,maximize=True);answer=float(weights[a,b].sum())
    assert -.00001<=answer<=1.00001;return min(1.,max(0.,answer))
def sample_indices(n):
    assert n>=256
    with np.errstate(over='ignore'):
        z=np.arange(n,dtype=np.uint64)+np.uint64(SEED);z=(z^(z>>30))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>27))*np.uint64(0x94d049bb133111eb);z=z^(z>>31)
    return np.sort(np.argpartition(z,255)[:256])
def self_checks():
    m=np.asarray([100.,150.,200.]);i=np.asarray([.2,.3,.5]);k=np.ones(3,bool)
    assert abs(cosine(m,i,k,m,i,k,300.,300.)-1)<1e-12
    assert abs(cosine(m,i,k,m+7,i,k,300.,307.)-1)<1e-12
    # One reference peak cannot explain two query peaks even inside the same window.
    assert abs(cosine(np.asarray([100.,100.005]),np.asarray([.5,.5]),np.ones(2,bool),np.asarray([100.]),np.asarray([1.]),np.ones(1,bool),300.,300.)-np.sqrt(.5))<1e-12
    assert cosine(m,i,k,np.asarray([71.,83.,97.]),i,k,300.,300.)==0
def load_inputs():
    qr=read(QUERIES/'SUMMARY.json');bridge=read(BRIDGE/'SUMMARY.json');manifest=read(REF/'bundle_manifest.json')
    assert qr['status']=='COMPLETE_ALL301_QUERY_VIEWS_NO_TRUTH' and qr['all301_included'] and qr['all_original_exact_and_l1_hashes_match']
    assert qr['cpu_total_with_schema_allowance']==EXPORT_CPU and sha(QUERIES/'FREEZE.json')==qr['freeze_sha256']
    assert sha(REF/'bundle_manifest.json')==BUNDLE_SHA and sha(BRIDGE/'data/acquisition_map.json')==ACQ_SHA
    for name,entry in qr['files'].items():assert sha(QUERIES/'data'/name)==entry['sha256']
    assert qr['files']['query_spectra.npz']['sha256']==QUERY_SHA
    assert sha(REF/'spectra.npz')==manifest['files']['spectra.npz']['sha256']
    assert bridge['counts']['identity_pairs_after_domain_check']==5217568 and bridge['counts']['view_pairs_after_domain_check']==5979604
    freeze={'before_spectral_values':True,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
            'query_summary_sha256':sha(QUERIES/'SUMMARY.json'),'query_export_freeze_sha256':sha(QUERIES/'FREEZE.json'),
            'query_files':qr['files'],'reference_manifest_sha256':BUNDLE_SHA,'reference_spectra_sha256':manifest['files']['spectra.npz']['sha256'],
            'acquisition_map_sha256':ACQ_SHA,'bridge_summary_sha256':sha(BRIDGE/'SUMMARY.json'),'query_truth_read':False,
            'cpu_worker_cap':CPU_CAP,'root_query_export_cpu_seconds':EXPORT_CPU,'historical_metadata_bridge_cpu_seconds':5.375}
    save(HERE/'FREEZE.json',freeze)
    fields=('mz','intensity','mask','precursor','identity','acquisition','acquisition_meta')
    with np.load(QUERIES/'data/query_spectra.npz',allow_pickle=False) as z:q={name:z[name] for name in fields}
    with np.load(REF/'spectra.npz',allow_pickle=False) as z:r={name:z[name] for name in fields}
    with np.load(QUERIES/'data/query_metadata.npz',allow_pickle=False) as z:meta={name:z[name] for name in ('domain_ok','compatible_reference_count','compatible_view_pairs')}
    ids=read(QUERIES/'data/query_ids.json');assert len(ids)==301 and ids==sorted(ids) and len(set(ids))==301
    assert len(q['mz'])==1452 and len(r['mz'])==85142 and np.array_equal(q['acquisition_meta'],r['acquisition_meta'])
    for table,n in ((q,301),(r,52189)):
        assert table['mz'].shape==table['intensity'].shape==table['mask'].shape==(len(table['mz']),96)
        assert np.isfinite(table['mz']).all() and np.isfinite(table['intensity']).all() and (table['intensity']>=0).all()
        assert (table['mask'].sum(1)>0).all() and np.allclose((table['intensity']*table['mask']).sum(1),1,atol=1e-5)
        assert np.isfinite(table['precursor']).all() and (table['precursor']>0).all()
        assert (table['identity']>=0).all() and (table['identity']<n).all()
    assert len(np.unique(q['identity']))==301 and len(np.unique(r['identity']))==52189
    assert meta['domain_ok'].shape==(301,) and meta['domain_ok'].dtype==bool
    return q,r,meta,qr
def make_bank(q,r,meta):
    domain=meta['domain_ok'];expected_rows=int(meta['compatible_reference_count'][domain].sum());expected_views=int(meta['compatible_view_pairs'][domain].sum())
    assert expected_rows==5217568 and expected_views==5979604
    arrays={}
    for name,n in [('bank_q',expected_rows),('bank_r',expected_rows),('view_q',expected_views),('view_r',expected_views),('view_row',expected_views)]:
        arrays[name]=np.lib.format.open_memmap(DATA/(name+'.npy'),mode='w+',dtype=np.int32,shape=(n,))
    ref_by_acq={int(a):np.flatnonzero(r['acquisition']==a).astype(np.int32) for a in np.unique(r['acquisition'])};refids_by_acq={a:np.unique(r['identity'][idx]) for a,idx in ref_by_acq.items()}
    row=0;view=0;query_counts=np.zeros(301,np.int32);query_view_counts=np.zeros(301,np.int32)
    for query in range(301):
        guard()
        if not domain[query]:continue
        qviews=np.flatnonzero((q['identity']==query)&(q['acquisition']>=0))
        acqs=np.unique(q['acquisition'][qviews]);parts=[refids_by_acq[int(a)] for a in acqs if int(a) in ref_by_acq]
        refs=np.unique(np.concatenate(parts)).astype(np.int32) if parts else np.empty(0,np.int32)
        assert len(refs)==int(meta['compatible_reference_count'][query]);query_counts[query]=len(refs)
        arrays['bank_q'][row:row+len(refs)]=query;arrays['bank_r'][row:row+len(refs)]=refs
        index=np.full(52189,-1,np.int32);index[refs]=np.arange(row,row+len(refs),dtype=np.int32)
        initial=view
        for qview in qviews:
            acq=int(q['acquisition'][qview])
            if acq not in ref_by_acq:continue
            refviews=ref_by_acq[acq];n=len(refviews);rows=index[r['identity'][refviews]];assert (rows>=0).all()
            arrays['view_q'][view:view+n]=qview;arrays['view_r'][view:view+n]=refviews;arrays['view_row'][view:view+n]=rows;view+=n
        query_view_counts[query]=view-initial;assert view-initial==int(meta['compatible_view_pairs'][query]);row+=len(refs)
    assert row==expected_rows and view==expected_views and np.count_nonzero(query_counts)==233
    for x in arrays.values():x.flush()
    np.save(DATA/'query_candidate_counts.npy',query_counts,allow_pickle=False);np.save(DATA/'query_view_pair_counts.npy',query_view_counts,allow_pickle=False)
    return arrays,query_counts
def main():
    DATA.mkdir(exist_ok=True);assert not (HERE/'FREEZE.json').exists();limits,control=controls();self_checks()
    done=threading.Event()
    def watchdog():
        while not done.wait(.2):
            if time.process_time()-CPU0>=CPU_CAP-1:
                save(HERE/'WATCHDOG.json',{'status':'INCOMPLETE','cpu_seconds':time.process_time()-CPU0,'pid':os.getpid()});os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start()
    state={'status':'INCOMPLETE','query_truths_read':False,'gpu_used':False,'new_downloads':0,'controls':control,'pid':os.getpid()}
    try:
        q,r,meta,qr=load_inputs();bank,counts=make_bank(q,r,meta)
        def score(i):
            a=int(bank['view_q'][i]);b=int(bank['view_r'][i])
            return cosine(q['mz'][a],q['intensity'][a],q['mask'][a],r['mz'][b],r['intensity'][b],r['mask'][b],q['precursor'][a],r['precursor'][b])
        chosen=sample_indices(len(bank['view_q']));start=time.process_time();sample={}
        for i in chosen:guard();sample[int(i)]=score(int(i))
        elapsed=time.process_time()-start;projected=elapsed/256*len(bank['view_q'])*1.5
        np.savez(DATA/'benchmark_cache.npz',view_row=chosen,score=np.asarray([sample[int(i)] for i in chosen],float))
        timing={'sample_pairs':256,'sample_cpu_seconds':elapsed,'projection_full_cpu_safety1p5':projected,'cpu_used_before_full':time.process_time()-CPU0,
                'reporting_margin_seconds':60,'sample_reused_without_recalculation':True,'sample_indices_sha256':hashlib.sha256(chosen.astype('<i8').tobytes()).hexdigest(),
                'gate_pass':time.process_time()-CPU0+projected+60<=CPU_CAP}
        save(HERE/'RUNTIME_PREFLIGHT.json',timing);state['runtime_preflight']=timing
        if not timing['gate_pass']:state['status']='BUDGET_INFEASIBLE_BEFORE_FULL'
        else:
            sums=np.zeros(len(bank['bank_q']),float);denominator=np.bincount(bank['view_row'],minlength=len(sums)).astype(np.int32);assert (denominator>0).all()
            for i,row in enumerate(bank['view_row']):
                if i%4096==0:guard()
                value=sample[i] if i in sample else score(i);sums[row]+=value
                if i%100000==0:save(HERE/'PROGRESS.json',{'completed_view_pairs':i+1,'required_view_pairs':len(bank['view_row']),'cpu_seconds':time.process_time()-CPU0,'query_truths_read':False})
            assert np.isfinite(sums).all();scores=(sums/denominator).astype(np.float32);assert ((scores>=0)&(scores<=1.00001)).all()
            np.save(DATA/'COSINE_1TO1_scores.npy',scores,allow_pickle=False);np.save(DATA/'identity_pair_view_counts.npy',denominator,allow_pickle=False)
            files={name:{'bytes':(DATA/name).stat().st_size,'sha256':sha(DATA/name)} for name in ('bank_q.npy','bank_r.npy','COSINE_1TO1_scores.npy','query_candidate_counts.npy','identity_pair_view_counts.npy')}
            freeze={'status':'COMPLETE_ALL301_COMPATIBLE_BANK_COSINE','files':files,'queries':301,'queries_with_scores':233,'identity_pairs':5217568,'view_pairs':5979604,
                    'source_freeze_sha256':sha(HERE/'FREEZE.json'),'query_ids_sha256':qr['files']['query_ids.json']['sha256'],'query_export_summary_sha256':sha(QUERIES/'SUMMARY.json'),
                    'reference_manifest_sha256':BUNDLE_SHA,'acquisition_map_sha256':ACQ_SHA,'cpu_seconds_this_worker':time.process_time()-CPU0,
                    'root_query_export_cpu_seconds_separate':EXPORT_CPU,'query_truths_read':False,'direction':'higher_is_better','reduction':'mean_all_compatible_view_pairs'}
            save(HERE/'SCORES_FREEZE.json',freeze);state.update(status=freeze['status'],queries=301,queries_with_scores=233,identity_pairs=5217568,view_pairs=5979604,
                  queries_outside_domain=int((~meta['domain_ok']).sum()),queries_with_no_compatible_reference=int(np.sum((counts==0)&meta['domain_ok'])),
                  score_freeze_sha256=sha(HERE/'SCORES_FREEZE.json'),top96_query={'truncated_views':qr['truncated_views'],'retained_intensity_mean':qr['retained_intensity_mean'],'retained_intensity_minimum':qr['retained_intensity_minimum']})
    except BaseException as exc:state['error_type']=type(exc).__name__;state['error_frames']=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]
    finally:
        state.update(cpu_seconds_this_worker=time.process_time()-CPU0,root_query_export_cpu_seconds_separate=EXPORT_CPU,historical_bridge_cpu_seconds_separate=5.375,
                     cpu_cap_this_worker=CPU_CAP,wall_seconds=time.monotonic()-WALL0,memory=limits.memory())
        save(HERE/'SUMMARY.json',state);done.set();print(state['status'])
if __name__=='__main__':main()
