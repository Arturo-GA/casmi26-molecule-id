"""Actual candidate proposals and official public features, without answer access."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd,pyarrow as pa
from rdkit import RDLogger,rdBase
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key

def main():
    assert not (HERE/'PREPARED.json').exists();disk();started=time.monotonic()
    state('PREPARING_QUERY_ONLY_POOLS',active_process=True)
    for folder in ('inputs','predictions','cache'):(HERE/folder).mkdir(exist_ok=True)
    assert rdBase.rdkitVersion=='2026.03.3'
    for path,digest in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/path)==digest,path
    p=loadz(R58/'output/proposals.npz');scores=np.load(R58/'fine_cache/scores.npy',mmap_mode='r',allow_pickle=False)
    supported=np.load(R58/'fine_cache/supported.npy',allow_pickle=False).astype(bool)
    source=sqlite3.connect(R58/'fine_cache/structures.sqlite')
    old_cache=sqlite3.connect(R58/'fine_cache/canonical_keys.sqlite');known=dict(old_cache.execute('SELECT normalized,metric_key FROM keys'));old_cache.close()
    cache=sqlite3.connect(HERE/'cache/control_keys.sqlite');cache.execute('CREATE TABLE keys(normalized TEXT PRIMARY KEY,metric_key TEXT)')
    base=pd.read_csv(R10/'output/r10_baseline_0479.csv',dtype=str)
    base_keys=read(R10/'post_run_candidate_keys.json')
    protection={v['molecule_id']:float(v['library_max'])>=.87 for v in read(R37/'inputs/candidate_pools.json')}
    freeze=read(R58/'PREDICTION_FREEZE.json');panels=[];new_keys=0
    for qi,(mid,text) in enumerate(base.itertuples(index=False,name=None)):
        assert mid==str(p['query_ids'][qi])
        original=[dict(smiles=s,key=base_keys[s]) for s in text.split(';')]
        assert len(original)==25 and len({v['key'] for v in original})==25
        pred=R58/'ranked'/f'q{qi:04d}.json';assert sha(pred)==freeze['files'][pred.name]
        branches={'B1':[dict(smiles=v['smiles'],key=v['key']) for v in read(pred)['arms']['fp_mass16']]}
        a,b=map(int,p['offsets'][qi:qi+2]);ids=p['indices'][a:b];eligible=np.flatnonzero(supported[ids])
        for arm,column in (('Cmass',4),('Cperm',9)):
            order=eligible[np.lexsort((p['source_rows'][ids[eligible]],-scores[a+eligible,column]))]
            chosen=[];seen=set()
            for j in order:
                idx=int(ids[j]);smiles,normal=source.execute('SELECT smiles,normalized FROM structures WHERE idx=?',(idx,)).fetchone()
                if normal not in known:
                    known[normal]=metric_key(normal);new_keys+=1
                    cache.execute('INSERT INTO keys VALUES (?,?)',(normal,known[normal]))
                key=known[normal]
                if not key or key in seen:continue
                seen.add(key);chosen.append(dict(smiles=smiles,key=key))
                if len(chosen)==100:break
            branches[arm]=chosen
        union=list(original);index={v['key']:i for i,v in enumerate(union)};membership={'C0':list(range(25))}
        for arm in ('B1','Cmass','Cperm'):
            select=list(range(25))
            for v in branches[arm]:
                if v['key'] not in index:index[v['key']]=len(union);union.append(v)
                ix=index[v['key']]
                if ix not in select:select.append(ix)
            membership[arm]=select
        panels.append(dict(molecule_id=mid,protected=protection[mid],candidates=union,arms=membership,base_n=25))
        cache.commit()
        if qi%16==0 or qi==511:
            state('PREPARING_QUERY_ONLY_POOLS',active_process=True,queries_done=qi+1,queries_total=512,new_control_keys=new_keys)
            print('POOLS',qi+1,'/512','new_keys',new_keys,flush=True)
    cache.close();source.close();save(HERE/'inputs/panels.json',panels)
    unique=sorted({v['smiles'] for panel in panels for v in panel['candidates']});lookup={s:i for i,s in enumerate(unique)}
    save(HERE/'inputs/structure_smiles.json',unique)
    old_smiles=read(R48/'inputs/public_candidate_smiles.json');old_lookup={s:i for i,s in enumerate(old_smiles)}
    old_fp=np.load(R48/'inputs/public_candidate_fps.npy',mmap_mode='r',allow_pickle=False)
    cfg=read(PUBLIC/'config.json');features=module('r59_public_features',PUBLIC/'features.py')
    packed=np.lib.format.open_memmap(HERE/'inputs/fingerprints.npy',mode='w+',dtype=np.uint8,shape=(len(unique),256))
    key_by_smiles={v['smiles']:v['key'] for panel in panels for v in panel['candidates']}
    computed=0;reused=0;phase=time.monotonic()
    for i,smiles in enumerate(unique):
        if smiles in old_lookup:packed[i]=old_fp[old_lookup[smiles]];reused+=1
        else:
            result=features.structure(smiles,cfg['fp_bits']);assert result[0]==key_by_smiles[smiles]
            packed[i]=np.packbits(result[-1]);computed+=1
        if i%500==0 or i+1==len(unique):
            packed.flush();disk();elapsed=time.monotonic()-phase
            state('PREPARING_PUBLIC_FINGERPRINTS',active_process=True,structures_done=i+1,structures_total=len(unique),seconds=elapsed,
                estimated_remaining_seconds=elapsed/(i+1)*(len(unique)-i-1))
            print('PUBLIC_FP',i+1,'/',len(unique),'seconds',round(elapsed,1),flush=True)
    packed.flush();del packed
    query=loadz(R48/'inputs/external_queries.npz');old_q={str(mid):i for i,mid in enumerate(query['query_ids'])}
    new_q={panel['molecule_id']:i for i,panel in enumerate(panels)}
    remap=np.array([new_q[str(mid)] for mid in query['query_ids']],dtype=np.int64)
    arrays={key:query[key] for key in ('peaks','lengths','meta','adduct','spectrum_ids')}
    arrays['query']=remap[query['query']];arrays['query_ids']=np.asarray([x['molecule_id'] for x in panels],dtype=str)
    arrays['candidate_offsets']=np.r_[0,np.cumsum([len(x['candidates']) for x in panels])].astype(np.int64)
    arrays['fp_indices']=np.array([lookup[v['smiles']] for panel in panels for v in panel['candidates']],dtype=np.int64)
    np.savez_compressed(HERE/'inputs/queries.npz',**arrays)
    reference=pd.read_parquet(R48/'inputs/external_candidates.parquet',columns=['molecule_id','smiles','metric_key'])
    old_scores=loadz(R48/'predictions/external_public_scores.npz');uniform=old_scores['names'].tolist().index('uniform')
    ref_lookup={(str(v.molecule_id),str(v.metric_key)):i for i,v in enumerate(reference.itertuples())}
    expected=np.stack([old_scores['scores'][:,uniform,ref_lookup[(panel['molecule_id'],v['key'])]] for panel in panels for v in panel['candidates'][:25]],axis=1)
    np.save(HERE/'inputs/baseline_score_reference.npy',expected,allow_pickle=False)
    inputs=list((HERE/'inputs').glob('*'))
    report=dict(status='QUERY_ONLY_INPUTS_FROZEN',utc=utc(),queries=512,unique_structures=len(unique),candidate_pairs=int(arrays['candidate_offsets'][-1]),
        new_control_keys=new_keys,fingerprints_computed=computed,fingerprints_reused=reused,seconds=time.monotonic()-started,
        files={path.name:sha(path) for path in inputs},labels_read=False,oracle_files_used=False)
    save(HERE/'PREPARED.json',report);state('READY_FOR_GPU',active_process=False);print(report['status'],flush=True)

if __name__=='__main__':main()
