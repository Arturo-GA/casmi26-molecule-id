"""Reuse frozen predictions and acquisition columns; never access answer files."""
from common import *
import collections, csv, time
import pyarrow as pa
import pyarrow.parquet as pq
from graph_fragments import fragments
pa.set_cpu_count(1)

def clean_view(row):
    ad=row['adduct']
    if ad not in AD:return None
    precursor=float(row['precursor_mz'])
    if not np.isfinite(precursor) or precursor<=10:return None
    x=np.asarray(row['ms2_mzs'],float);y=np.asarray(row['ms2_normalized_intensities'],float)
    if len(x)!=len(y):raise ValueError('Unequal peak arrays')
    valid=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<precursor-1.5)&(y>0)
    x,y=x[valid],y[valid]
    if len(x)==0:return None
    ux,ix=np.unique(x,return_inverse=True);y=np.bincount(ix,weights=y);x=ux
    total=y.sum();maximum=y.max();ix=np.flatnonzero(y>=maximum*.001)
    ix=ix[np.lexsort((x[ix],-y[ix]))[:P]];ix=ix[np.argsort(x[ix])]
    energy=None
    if row['collision_energy_orig_units']=='eV' and row['collision_energy_ev'] is not None:
        es=np.asarray(row['collision_energy_ev'],float).reshape(-1)
        es=es[np.isfinite(es)&(es>=0)&(es<=200)]
        if len(es):energy=float(es.mean())
    return dict(adduct=ad,precursor=precursor,energy=energy,mz=x[ix].tolist(),weights=(y[ix]/total).tolist(),amplitude=(y[ix]/maximum).tolist(),peaks_clean=len(x),retained_fraction=float(y[ix].sum()/total))

def choose(rows):
    views=[v for r in rows if (v:=clean_view(r)) is not None]
    def token(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
    views={token(v):v for v in views};remaining=list(views.values())
    remaining.sort(key=lambda v:(-len(v['mz']),-v['retained_fraction'],token(v)))
    selected=[]
    while remaining and len(selected)<V:
        def key(v):
            new=int(all(v['adduct']!=z['adduct'] for z in selected))
            gaps=[abs(v['energy']-z['energy']) for z in selected if v['energy'] is not None and z['energy'] is not None]
            return new,min(gaps) if gaps else 0,len(v['mz']),v['retained_fraction'],token(v)
        v=remaining[0] if not selected else max(remaining,key=key)
        selected.append(v);remaining.remove(v)
    return selected

def main():
    start=time.monotonic();assert not (HERE/'inputs/manifest.json').exists()
    r20=ROOT/'experiments/r20_individual_blind200';r10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
    assert read(r10/'post_run_audit.json')['status']=='PASS_AUDIT_HYPOTHESIS_NOT_ESTABLISHED'
    assert read(r20/'audit.json')['status']=='PASS'
    freeze20=read(r20/'final_freeze.json')['hashes'];pins={}
    def pin(p):
        digest=sha(p);pins[str(p.relative_to(ROOT))]=digest
        if p.is_relative_to(r20) and str(p.relative_to(r20)).replace('\\','/') in freeze20:
            assert digest==freeze20[str(p.relative_to(r20)).replace('\\','/')]
        return p
    raw=collections.defaultdict(list)
    for name,p in [('R20',r20/'inputs/queries.parquet'),('R10',r10/'upload/queries.parquet')]:
        for row in pq.read_table(pin(p),use_threads=False).to_pylist():raw[name+':'+row['molecule_id']].append(row)
    rankings={};old_cov={}
    auto=read(pin(r20/'automatic_rankings.json'))
    for mid,arms in auto.items():
        d=read(pin(r20/'dossiers'/f'{mid}.json'));props={c['candidate_id']:c for c in d['candidates']}
        rankings['R20:'+mid]={arm:[props[c]['smiles'] for c in arms[arm+'_R13_8601'][:25]] for arm in ('original','expanded')}
        old_cov['R20:'+mid]={c['smiles']:c['coverage'] for c in d['candidates']}
    with pin(r10/'output/r10_baseline_0479.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):rankings['R10:'+r['molecule_id']]={'community':[s for s in r['smiles'].split(';') if s]}
    library=collections.defaultdict(float)
    for r in pq.read_table(pin(r10/'output/neural_candidate_features.parquet'),columns=['molecule_id','library_max'],use_threads=False).to_pylist():library['R10:'+r['molecule_id']]=max(library['R10:'+r['molecule_id']],float(r['library_max']))
    ids=sorted(rankings);assert len(ids)==712 and set(ids)==set(raw)
    smiles=sorted({s for arms in rankings.values() for ss in arms.values() for s in ss});by={s:i for i,s in enumerate(smiles)}
    arrays={k:np.zeros((len(ids),V,P),np.float64) for k in ('mz','weights','amplitude')}
    arrays.update(precursor=np.zeros((len(ids),V)),adduct=np.full((len(ids),V),-1,np.int16),energy=np.full((len(ids),V),np.nan),valid=np.zeros((len(ids),V),bool),comparable=np.zeros((len(ids),V,V),bool))
    queries=[];pair_q=[];pair_c=[];offsets=[0]
    for qi,mid in enumerate(ids):
        views=choose(raw[mid]);ss=sorted(set(s for a in rankings[mid].values() for s in a))
        for vi,v in enumerate(views):
            n=len(v['mz'])
            for k in ('mz','weights','amplitude'):arrays[k][qi,vi,:n]=v[k]
            arrays['precursor'][qi,vi]=v['precursor'];arrays['adduct'][qi,vi]=list(AD).index(v['adduct']);arrays['valid'][qi,vi]=True
            if v['energy'] is not None:arrays['energy'][qi,vi]=v['energy']
        for i,a in enumerate(views):
            for j,b in enumerate(views):arrays['comparable'][qi,i,j]=(i!=j and (a['adduct']!=b['adduct'] or (a['energy'] is not None and b['energy'] is not None and abs(a['energy']-b['energy'])>=5)))
        pair_q.extend([qi]*len(ss));pair_c.extend([by[s] for s in ss]);offsets.append(len(pair_q))
        queries.append(dict(id=mid,views=views,smiles=ss,rankings=rankings[mid],protected=library[mid]>=.9,raw_views=len(raw[mid])))
    arrays.update(pair_q=np.array(pair_q,np.int32),pair_c=np.array(pair_c,np.int32),offsets=np.array(offsets,np.int64))
    (HERE/'inputs').mkdir(exist_ok=True);np.savez_compressed(HERE/'inputs/queries.npz',**arrays)
    save(HERE/'inputs/queries.json',queries);save(HERE/'inputs/legacy_coverage.json',old_cov)
    fm=[];fk=[];fb=[];fc=[];fo=[0];props=[];counts=collections.Counter()
    for i,s in enumerate(smiles):
        f=fragments(s)
        if f['supported']:
            fm.append(f.pop('fragment_mass'));fk.append(f.pop('fragment_cut'));fb.append(f.pop('fragment_mask'));fc.append(f.pop('control_mask'));fo.append(fo[-1]+len(fm[-1]))
        else:fo.append(fo[-1]);counts[f['reason']]+=1
        props.append(dict(smiles=s,**f))
        if (i+1)%1000==0:print('FRAGMENTS',i+1,'/',len(smiles),'seconds',round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(HERE/'inputs/fragments.npz',mass=np.concatenate(fm),cuts=np.concatenate(fk),mask=np.concatenate(fb),control_mask=np.concatenate(fc),offsets=np.array(fo,np.int64))
    save(HERE/'inputs/molecules.json',props)
    manifest=dict(status='PREPARED',utc=utc(),queries=len(ids),candidate_pairs=len(pair_c),unique_structures=len(smiles),fragments=int(fo[-1]),unsupported_reasons=dict(counts),protected_queries=sum(q['protected'] for q in queries),labels_read=False,retrospective_development_only=True,seconds=time.monotonic()-start,source_pins=pins,
        input_hashes={p.name:sha(p) for p in (HERE/'inputs').iterdir() if p.is_file()},code={p.name:sha(p) for p in HERE.glob('*.py')},protocol_sha256=sha(HERE/'PROTOCOL.txt'))
    save(HERE/'inputs/manifest.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k not in ('source_pins','input_hashes','code')},indent=2),flush=True)

if __name__=='__main__':main()
