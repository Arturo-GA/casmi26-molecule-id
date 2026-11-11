"""Custodian only: select once, output aggregates, never print individual truth."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
from survey import HERE,ROOT,read,sha,walk
import collections,hashlib,json,time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RAW=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def digest(x):return hashlib.sha256(str(x).encode()).hexdigest()
def main():
    t=time.monotonic();assert not (HERE/'sealed/answer_key.json').exists();assert (HERE/'PROTOCOL.txt').is_file()
    survey=read(HERE/'survey.json');keys=set();scaffolds=set()
    for rel,pin in survey['exclusion_pins'].items():
        p=ROOT/rel;assert sha(p)==pin;walk(read(p),keys,scaffolds)
    r19=ROOT/'experiments/r19_mixed_blind200';assert sha(r19/'sealed/reservoir.json')==read(r19/'survey.json')['reservoir_sha256']
    props={r['key']:r for r in read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json')}
    neural=ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet'
    split={r['key']:r['split'] for r in pq.read_table(neural,columns=['key','split'],use_threads=False).to_pylist()}
    pool=[r for r in read(r19/'sealed/reservoir.json') if r['source']=='enveda-180' and r['key'] not in keys and split.get(r['key'])=='validation']
    assert len(pool)==10136
    pool.sort(key=lambda r:digest('R23_ENVEDA_20261102_v1:'+r['key']));queue=pool[:200]
    wanted=np.array(sorted({v['row'] for r in queue for v in r['views']}));offset=0;raw={}
    for b in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=RAW,use_threads=False):
        lo,hi=np.searchsorted(wanted,[offset,offset+len(b)])
        if hi>lo:
            for ix,row in zip(wanted[lo:hi],b.take(pa.array(wanted[lo:hi]-offset)).to_pylist()):raw[int(ix)]=row
        offset+=len(b)
    selected=[];rejected=0
    for r in queue:
        views=[]
        for v in r['views']:
            row=raw[v['row']];x=np.asarray(row['ms2_mzs']);y=np.asarray(row['ms2_normalized_intensities'])
            if len(x)!=len(y):continue
            ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<float(row['precursor_mz'])-1.5)&(y>0)
            if ok.sum()>=5:views.append(v)
        if views:selected.append(dict(r,views=views))
        else:rejected+=1
        if len(selected)==100:break
    assert len(selected)==100
    selected=[selected[i] for i in np.random.default_rng(23001).permutation(100)]
    ans={};queries=[]
    for i,r in enumerate(selected,1):
        mid=f'Z{i:03d}';m=props[r['key']]
        for j,v in enumerate(r['views'],1):queries.append(dict(molecule_id=mid,spectrum_id=f'{mid}_V{j}',**raw[v['row']]))
        ans[mid]=dict(key=r['key'],smiles=m['smiles'],formula=m['formula'],scaffold=m['scaffold'],source=r['source'],rare=r['rare'],rows=[v['row'] for v in r['views']],old_scaffold=m['scaffold'] in scaffolds,public_neural_split=split[r['key']],public_final_neural_exposed=True)
    up=HERE/'upload';up.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(queries),up/'queries.parquet')
    (up/'sample.csv').write_text('molecule_id,smiles\n'+''.join(mid+',CCO\n' for mid in ans),encoding='utf-8')
    save(HERE/'sealed/answer_key.json',ans);save(HERE/'query_ids.json',list(ans))
    save(up/'reference_mask.json',dict(metric_key_sha256=sorted(digest(a['key']) for a in ans.values()),n_queries=100,scope='all references, including cross-source aliases; not teacher input'))
    metric=ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet'
    pq.write_table(pq.read_table(metric,columns=['normalized_smiles','metric_key'],use_threads=False),up/'official_metric_lookup.parquet')
    report=dict(status='SELECTED_BLIND',queries=100,spectra=len(queries),eligible=len(pool),no_usable_view_rejections=rejected,source='enveda-180',rare=sum(a['rare'] for a in ans.values()),new_scaffolds=sum(not a['old_scaffold'] for a in ans.values()),distinct_scaffolds=len({a['scaffold'] for a in ans.values()}),public_neural_final_exposed=100,new_to_own_history=100,selection_uses_no_model_outcomes=True,labels_opened_by_assistant=False,protocol_sha256=sha(HERE/'PROTOCOL.txt'),answer_commitment=sha(HERE/'sealed/answer_key.json'),exclusion_pins=survey['exclusion_pins'],files={p.name:sha(p) for p in up.iterdir() if p.is_file()},public_training_scope_sha256=sha(HERE/'public_training_audit/training_result.json'),seconds=time.monotonic()-t)
    save(HERE/'preparation_audit.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('exclusion_pins','files')},indent=2))
if __name__=='__main__':main()
