"""Reserve training data without seeing model outputs; keep both new tests sealed."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import collections,ctypes,hashlib,json,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];UP=HERE/'upload';START=time.monotonic()
if os.name=='nt':
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p;ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
pa.set_cpu_count(1)
AD={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
RAW=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def h(s):return hashlib.sha256(('R22-data-20261102:'+str(s)).encode()).hexdigest()
def main():
    assert not (UP/'data_manifest.json').exists();UP.mkdir(exist_ok=True)
    r19=ROOT/'experiments/r19_mixed_blind200';r20=ROOT/'experiments/r20_individual_blind200';r10=ROOT/'experiments/r10_r8_confirmation_0479_gpu';p1=ROOT/'experiments/r21_connected_evidence';p2=ROOT/'experiments/r21_signal_confirmation_gpu_v2'
    survey=read(r19/'survey.json');assert sha(r19/'sealed/reservoir.json')==survey['reservoir_sha256']
    catalog=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={m['key']:m for m in catalog}
    old=[*read(r19/'sealed/development_answers.json').values(),*read(r19/'sealed/confirmation_answers.json').values(),*read(r20/'sealed/answer_key.json').values(),*read(r10/'upload/labels.json'),*read(p2/'sealed/all_labels.json')]
    oldk={r['key'] for r in old};olds={r['scaffold'] for r in old};oldf={r['formula'] for r in old}
    reservoir=[r for r in read(r19/'sealed/reservoir.json') if r['novelty']=='strict' and r['key'] not in oldk and props[r['key']]['scaffold'] not in olds and props[r['key']]['formula'] not in oldf]
    parent=list(range(len(reservoir)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(reservoir):
        for field in ('scaffold','formula'):
            value=(field,props[r['key']][field])
            if value in seen:parent[root(i)]=root(seen[value])
            else:seen[value]=i
    components=collections.defaultdict(list)
    for i in range(len(reservoir)):components[root(i)].append(i)
    available=collections.defaultdict(list)
    for ids in components.values():
        tag=min(h(reservoir[i]['key']) for i in ids);split='validation' if int(h('split:'+tag)[:12],16)%5==0 else 'train'
        for i in ids:available[split].append(reservoir[i])
    chosen=[]
    for split,target in [('train',4096),('validation',512)]:
        assert len(available[split])>=target,(split,len(available[split]))
        ordered=sorted(available[split],key=lambda r:h('sample:'+r['key']));sel=[];used=set()
        for src,n in [('enveda-180',target//2),('gnps',target//4),('massbank',target//8),('riken',target//8)]:
            take=[r for r in ordered if r['source']==src][:n];sel.extend(take);used.update(r['key'] for r in take)
        sel.extend([r for r in ordered if r['key'] not in used][:target-len(sel)]);assert len(sel)==target
        chosen.extend((split,r) for r in sel)
    wanted=np.array(sorted({v['row'] for _,r in chosen for v in r['views']}));raw={};offset=0
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=RAW,use_threads=False):
        a,b=np.searchsorted(wanted,[offset,offset+len(batch)])
        if b>a:
            for ix,r in zip(wanted[a:b],batch.take(pa.array(wanted[a:b]-offset)).to_pylist()):raw[int(ix)]=r
        offset+=len(batch)
    rows=[];labels=[];pools={};failures=[];masses=np.array([m['mass'] for m in catalog]);mi=np.argsort(masses,kind='stable');ms=masses[mi]
    chosen=sorted(chosen,key=lambda sr:h('opaque:'+sr[1]['key']))
    for i,(split,r) in enumerate(chosen):
        mid=f'R22P_{i:05d}';views=[]
        for v in r['views']:
            rec=raw[v['row']];x=np.asarray(rec['ms2_mzs']);y=np.asarray(rec['ms2_normalized_intensities']);prec=float(rec['precursor_mz'])
            if len(x)==len(y) and (np.isfinite(x)&np.isfinite(y)&(x>10)&(x<prec-1.5)&(y>0)).sum()>=5:views.append(v)
        # Do not silently replace an unusable selected query with an easier one.
        if not views:failures.append(mid)
        for j,v in enumerate(views):rows.append(dict(molecule_id=mid,spectrum_id=f'{mid}_V{j}',**raw[v['row']]))
        nm=float(np.median([raw[v['row']]['precursor_mz']-AD[raw[v['row']]['adduct']] for v in views])) if views else None
        if nm is not None:
            left=np.searchsorted(ms,nm*(1-10e-6),'left');right=np.searchsorted(ms,nm*(1+10e-6),'right');cand=mi[left:right].tolist();cand.sort(key=lambda j:h('candidate:'+mid+':'+catalog[j]['smiles']));cand=cand[:128]
        else:cand=[]
        pools[mid]=[catalog[j]['smiles'] for j in cand];m=props[r['key']]
        labels.append(dict(molecule_id=mid,split=split,key=r['key'],formula=m['formula'],scaffold=m['scaffold'],source=r['source'],rows=[v['row'] for v in views]))
    assert not {r['scaffold'] for r in labels if r['split']=='train'}&{r['scaffold'] for r in labels if r['split']=='validation'}
    assert not {r['formula'] for r in labels if r['split']=='train'}&{r['formula'] for r in labels if r['split']=='validation'}
    schema=pq.ParquetFile(ROOT/'data/test.parquet').schema_arrow.remove_metadata();pq.write_table(pa.Table.from_pylist(rows,schema=schema),UP/'pretrain_queries.parquet')
    save(UP/'pretrain_labels.json',labels);save(UP/'pretrain_pools.json',pools)
    needed={s for ss in pools.values() for s in ss};save(UP/'pretrain_candidate_keys.json',{m['smiles']:m['key'] for m in catalog if m['smiles'] in needed})
    # Already observed strong-base data: no fresh test answers in this cache.
    with np.load(p1/'results/features.npz') as z:f=z['features'];sc=z['control'];pqids=z['pair_q'];pcids=z['pair_c']
    molecules=read(p1/'inputs/molecules.json');by={m['smiles']:i for i,m in enumerate(molecules)};qs=read(p1/'inputs/queries.json');adapt=[];af=[];ac=[];support=[]
    for qi,q in enumerate(qs):
        if not q['id'].startswith('R10:'):continue
        ss=q['rankings']['community'];lookup={int(pcids[j]):j for j in np.flatnonzero(pqids==qi)};ix=[lookup[by[s]] for s in ss];arr=np.zeros((25,12));arr[:len(ss)]=f[ix];cf=np.zeros_like(arr);cf[:len(ss)]=sc[ix];af.append(arr);ac.append(cf)
        su=np.zeros(25,bool);su[:len(ss)]=[molecules[by[s]]['supported'] for s in ss];support.append(su)
        adapt.append(dict(molecule_id=q['id'].split(':',1)[1],smiles=ss,formulas=[molecules[by[s]]['formula'] for s in ss],protected=q['protected']))
    np.savez_compressed(UP/'adaptation_features.npz',features=np.stack(af),control=np.stack(ac),supported=np.stack(support))
    save(UP/'adaptation_index.json',adapt);save(UP/'adaptation_labels.json',[dict(r,split='train' if r['split']=='confirmation' else 'validation') for r in read(r10/'upload/labels.json')])
    save(UP/'adaptation_candidate_keys.json',read(r10/'post_run_candidate_keys.json'))
    manifest=dict(status='PREPARED_NO_MODELS_RUN',pretrain_counts=dict(collections.Counter(r['split'] for r in labels)),source_counts={split:dict(collections.Counter(r['source'] for r in labels if r['split']==split)) for split in ('train','validation')},available={k:len(v) for k,v in available.items()},spectra=len(rows),candidate_pairs=sum(map(len,pools.values())),unique_candidates=len(needed),unusable_queries=failures,empty_pools=sum(not ss for ss in pools.values()),training_validation_formula_scaffold_disjoint=True,fresh_tests_excluded=True,adaptation_queries=len(adapt),selection_uses_predictions=False,seconds=time.monotonic()-START,protocol_sha256=sha(HERE/'PROTOCOL.txt'),files={p.name:sha(p) for p in UP.iterdir() if p.is_file()},exclusion_pins=survey['exclusion_pins'])
    save(UP/'data_manifest.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k not in ('files','exclusion_pins')},indent=2),flush=True)
if __name__=='__main__':main()
