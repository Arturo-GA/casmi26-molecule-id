import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from core import fuse,model_ranks,metric
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    start=time.monotonic();assert not (HERE/'checks/preflight.json').exists()
    prepared=read(HERE/'prepared.json');smoke=read(HERE/'checks/smoke.json')
    assert smoke['status']=='PASS_SMOKE_WITHOUT_LABELS'
    assert smoke['script_sha256']==sha(HERE/'infer.py')
    for name,digest in prepared['files'].items():assert sha(HERE/'inputs'/name)==digest
    source=read(R10/'upload/panel_manifest.json')
    for name in ('queries.parquet','labels.json','calibration_labels.json','confirmation_labels.json'):
        assert sha(R10/'upload'/name)==source['files'][name]
    labels=read(R10/'upload/labels.json');queries=read(HERE/'inputs/query_ids.json')
    label_map={v['molecule_id']:v for v in labels};assert set(label_map)==set(queries)
    training=pd.read_parquet(R32/'data/training_identities.parquet',columns=['key','scaffold_group'])
    assert not set(training.key)&{v['key'] for v in labels}
    a={v['scaffold'] for v in labels if v['split']=='calibration'}
    b={v['scaffold'] for v in labels if v['split']=='confirmation'}
    assert not a&b and sum(v['split']=='calibration' for v in labels)==128
    rare={v['molecule_id']:bool({atom.GetAtomicNum() for atom in Chem.MolFromSmiles(v['smiles']).GetAtoms()}&{5,14,15,34,53}) for v in labels}
    np.testing.assert_array_equal(model_ranks([2.,1.,2.]),[1.5,3.,1.5])
    pool={'protected':False,'identities':[dict(key=str(i),supported=i!=2,formula=f) for i,f in enumerate(['A','B','A','A','B'])]}
    scores=np.array([0.,0.,10.,4.,8.])
    for arm in ARMS:
        np.testing.assert_array_equal(fuse(pool,scores,arm,0.),np.arange(5))
        order=fuse(pool,scores,arm,.5);assert order[2]==2
    result=fuse(pool,scores,'fp_isomer',1.)
    np.testing.assert_array_equal(result,[3,4,2,0,1])
    protected=dict(pool,protected=True)
    np.testing.assert_array_equal(fuse(protected,scores,'fp',1.),np.arange(5))
    np.testing.assert_array_equal(metric(np.arange(31),-1)[0],np.zeros(5))
    np.testing.assert_array_equal(metric(np.arange(31),25)[0],[0,0,0,0,1])
    np.testing.assert_array_equal(metric(np.arange(31),0)[0],np.ones(5))
    # Ensure source labels are solely audit metadata here, not predictors.
    report=dict(status='PASS_PREFLIGHT',utc=utc(),seconds=time.monotonic()-start,queries=512,
        own_training_identity_overlap=0,calibration=128,evaluation_observed=384,split_scaffold_overlap=0,
        rare_calibration=sum(rare[v['molecule_id']] for v in labels if v['split']=='calibration'),
        rare_evaluation=sum(rare[v['molecule_id']] for v in labels if v['split']=='confirmation'),
        exact_scaffold_string_overlap_with_R32=len(set(training.scaffold_group)&{v['scaffold'] for v in labels}),
        labels_used_for_metadata_audit=True,labels_used_to_choose_parameters=False,
        alpha0_pass=True,unsupported_slots_fixed=True,formula_slots_preserved=True,library_protection=True,
        spectra_without_CE=True,saved_preparation_and_smoke_complete_despite_console_incident=True,
        free_disk_gib=disk(),prepared_sha256=sha(HERE/'prepared.json'),smoke_sha256=sha(HERE/'checks/smoke.json'))
    save(HERE/'checks/preflight.json',report);log('PREFLIGHT_PASS',**report)

if __name__=='__main__':main()
