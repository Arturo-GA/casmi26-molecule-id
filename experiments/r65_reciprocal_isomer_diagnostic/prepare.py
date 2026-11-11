import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commond import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not(D/'PREPARED.json').exists();c.disk()
    assert c.read(D/'CPU_PREFLIGHT.json')['status']=='PASS'
    census=c.read(D/'CENSUS.json')
    for n,h in census['files'].items():assert c.sha(D/n)==h,n
    for n,h in census['source_pins'].items():assert c.sha(c.ROOT/n)==h,n
    pairs=pd.read_parquet(D/'pairs.parquet');native=np.load(D/'native_views.npy')
    cond=np.load(c.R32/'data/conditions.npy',mmap_mode='r');ad=np.load(c.R32/'data/adduct.npy',mmap_mode='r');ins=np.load(c.R32/'data/instrument.npy',mmap_mode='r')
    query_map={};views=[];overrides=[];override_mask=[];cases=[]
    def query(rows,override=None):
        key=(tuple(int(i) for i in rows),None if override is None else np.asarray(override,np.float32).tobytes())
        if key not in query_map:
            query_map[key]=len(views);views.append(list(rows)+[-1]*(2-len(rows)))
            overrides.append(np.zeros(6,np.float32) if override is None else np.array(override,np.float32));override_mask.append(override is not None)
        return query_map[key]
    for r in pairs.itertuples():
        cases.append(dict(case=len(cases),setting='native',pair=int(r.pair),qa=int(r.qa),qb=int(r.qb),query_a=query(native[r.qa]),query_b=query(native[r.qb])))
        if r.matched:
            sa,sb=int(r.row_a),int(r.row_b)
            assert ad[sa]==ad[sb] and ins[sa]==ins[sb]
            assert np.max(abs(cond[sa,1:]-cond[sb,1:]))<1e-5
            cases.append(dict(case=len(cases),setting='matched',pair=int(r.pair),qa=int(r.qa),qb=int(r.qb),query_a=query([sa]),query_b=query([sb])))
            shared=np.asarray((cond[sa]+cond[sb])*.5,np.float32)
            cases.append(dict(case=len(cases),setting='shared',pair=int(r.pair),qa=int(r.qa),qb=int(r.qb),query_a=query([sa],shared),query_b=query([sb],shared)))
    frame=pd.DataFrame(cases);frame.to_parquet(D/'cases.parquet',index=False)
    np.save(D/'query_views.npy',np.array(views,np.int64));np.save(D/'query_condition_override.npy',np.array(overrides,np.float32));np.save(D/'query_override_mask.npy',np.array(override_mask,bool))
    # GPU uses NumPy only; no change to the RSNA interpreter dependencies.
    np.savez(D/'cases.npz',setting=frame.setting.map({'native':0,'matched':1,'shared':2}).to_numpy(),pair=frame.pair.to_numpy(),qa=frame.qa.to_numpy(),qb=frame.qb.to_numpy(),
             query_a=frame.query_a.to_numpy(),query_b=frame.query_b.to_numpy())
    pins=dict(c.read(C/'RUN_FREEZE.json')['files'])
    for folder,manifest in [(C,'TRAINING_COMPLETE.json')]:
        for n,h in c.read(folder/manifest)['files'].items():pins[str((folder/n).relative_to(c.ROOT))]=h
    pins.update(census['source_pins'])
    for p in [C/'REVIEW_AUDIT.json',C/'RESULTS.json',C/'runtimec.py',C/'inferc.py',A/'models/global_step2400.pt',D/'CENSUS.json',D/'CPU_PREFLIGHT.json']+list(D.glob('*.py'))+list(D.glob('*.npy'))+list(D.glob('*.parquet'))+list(D.glob('*.npz'))+[D/'PROTOCOL.txt']:
        pins[str(p.relative_to(c.ROOT))]=c.sha(p)
    for n,h in pins.items():assert c.sha(c.ROOT/n)==h,n
    c.save(D/'PREPARED.json',dict(utc=c.utc(),files=pins,queries=len(views),cases=len(cases),
           settings=frame.setting.value_counts().to_dict(),query_views_presentations=int(sum(v>=0 for vv in views for v in vv)),
           matched_intervention_uses_pair_metadata=True,known_labels_for_pair_construction=True,new_training=False,reserves_opened=False))
    state('PREPARED',active_process=False);cycle('PREPARED')
    print('PREPARED',len(views),'queries',len(cases),'cases',frame.setting.value_counts().to_dict(),flush=True)

if __name__=='__main__':main()
