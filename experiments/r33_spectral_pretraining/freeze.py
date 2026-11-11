import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r33_common import *

def main():
    dest=HERE/'RUN_FREEZE.json';assert not dest.exists()
    prepared=read(HERE/'prepared.json');smoke=read(HERE/'checks/smoke.json');base=read(R32/'DAY1_FREEZE.json')
    assert prepared['status']=='PREPARED' and smoke['status']=='PASS_R33_SMOKE'
    for path,digest in prepared['files'].items():assert sha(HERE/path)==digest,path
    for path,digest in smoke['files'].items():assert sha(HERE/path)==digest,path
    assert prepared['code_sha256']==sha(HERE/'prepare.py') and prepared['config_sha256']==sha(HERE/'config.json')
    for path,digest in base['files'].items():assert sha(R32/path)==digest,path
    paths=['r33_common.py','prepare.py','runtime.py','control.py','evaluation.py','smoke.py','train.py','freeze.py',
        'PROTOCOL.txt','config.json','prepared.json','checks/smoke.json']+list(prepared['files'])
    result=dict(status='READY_TO_START',utc=utc(),main_training_started=False,
        files={path:sha(HERE/path) for path in paths},
        R32_code={path:sha(R32/path) for path in ['foundation_model.py','training_io.py','scientific_objective.py','DAY1_FREEZE.json']},
        no_external_data_added=True,no_confirmation_access=True,no_NIST=True,
        trainable_parameters=smoke['trainable_parameters'],total_model_parameters=smoke['main_parameters'],
        control_parameters=smoke['control_parameters'],steps=prepared['total_steps'],identity_epochs=8,
        measured_seconds_per_step_with_control=smoke['seconds_per_step'],local_estimate_hours=[6,8],free_disk_gib=disk())
    save(dest,result);state('READY_TO_START',active_process=False,pid=None,freeze_sha256=sha(dest))
    print(json.dumps({k:v for k,v in result.items() if k not in ['files','R32_code']},indent=2))

if __name__=='__main__':main()
