"""Use R60 frozen answer-free panels and verified exact-input public features."""
import sys,sqlite3,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'PREPARED.json').exists();disk();begun=time.monotonic()
    for folder in ('inputs','predictions','cache'):(HERE/folder).mkdir(exist_ok=True)
    state('PREPARING_VERIFIED_INPUTS',active_process=True)
    for path,h in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/path)==h,path
    r60=ROOT/'experiments/r60_identity_contract';frozen=read(r60/'CORRECTED_RANKING_FREEZE.json')
    assert frozen['labels_read'] is False
    assert sha(r60/'corrected_panels.json')==frozen['panels_sha256']
    assert sha(r60/'cache/raw_identity.sqlite')==frozen['cache_sha256']
    panels=read(r60/'corrected_panels.json');assert len(panels)==512
    save(HERE/'inputs/panels.json',panels)
    smiles=sorted({v['smiles'] for p in panels for v in p['candidates']});lookup={s:i for i,s in enumerate(smiles)}
    keys={}
    for p in panels:
        assert p['base_n']==25 and p['arms']['C0']==list(range(25))
        assert len({v['key'] for v in p['candidates']})==len(p['candidates'])
        for v in p['candidates']:
            if v['smiles'] in keys:assert keys[v['smiles']]==v['key']
            keys[v['smiles']]=v['key']
    save(HERE/'inputs/structure_smiles.json',smiles)
    db=sqlite3.connect(f'file:{(r60/"cache/raw_identity.sqlite").as_posix()}?mode=ro',uri=True)
    fp=np.lib.format.open_memmap(HERE/'inputs/fingerprints.npy',mode='w+',dtype=np.uint8,shape=(len(smiles),256))
    for i,s in enumerate(smiles):
        row=db.execute('SELECT metric_key,fp FROM identity WHERE smiles=?',(s,)).fetchone()
        assert row is not None and row[0]==keys[s] and len(row[1])==256,(i,s)
        fp[i]=np.frombuffer(row[1],np.uint8)
    fp.flush();del fp;db.close()
    q=loadz(R48/'inputs/external_queries.npz');target={p['molecule_id']:i for i,p in enumerate(panels)}
    remap=np.asarray([target[str(mid)] for mid in q['query_ids']],np.int64)
    arrays={key:q[key] for key in ('peaks','lengths','meta','adduct','spectrum_ids')}
    arrays['query']=remap[q['query']];arrays['query_ids']=np.asarray([p['molecule_id'] for p in panels],dtype=str)
    arrays['candidate_offsets']=np.r_[0,np.cumsum([len(p['candidates']) for p in panels])].astype(np.int64)
    arrays['fp_indices']=np.asarray([lookup[v['smiles']] for p in panels for v in p['candidates']],np.int64)
    np.savez_compressed(HERE/'inputs/queries.npz',**arrays)
    reference=pd.read_parquet(R48/'inputs/external_candidates.parquet',columns=['molecule_id','smiles','metric_key'])
    old=loadz(R48/'predictions/external_public_scores.npz');uniform=old['names'].tolist().index('uniform')
    ref={(str(v.molecule_id),str(v.metric_key)):i for i,v in enumerate(reference.itertuples())}
    expected=np.stack([old['scores'][:,uniform,ref[(p['molecule_id'],v['key'])]] for p in panels for v in p['candidates'][:25]],axis=1)
    np.save(HERE/'inputs/baseline_score_reference.npy',expected,allow_pickle=False)
    report=dict(status='QUERY_ONLY_INPUTS_FROZEN',utc=utc(),queries=512,unique_structures=len(smiles),candidate_pairs=int(arrays['candidate_offsets'][-1]),
        seconds=time.monotonic()-begun,files={p.name:sha(p) for p in (HERE/'inputs').iterdir()},
        source_corrected_prediction_freeze_sha256=sha(r60/'CORRECTED_RANKING_FREEZE.json'),labels_read=False,oracle_files_used=False,all_features_reused_from_verified_r60=True)
    save(HERE/'PREPARED.json',report);state('READY_FOR_GPU',active_process=False)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
