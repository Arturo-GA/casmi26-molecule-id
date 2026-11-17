"""Seal persisted continuation rows after user-requested interruption; no chemistry."""
import json,hashlib,datetime as dt
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def main():
    freeze=load(HERE/'RESUME_01_FREEZE.json')
    for name,digest in freeze['original_artifact_sha256'].items():assert sha(HERE/name)==digest
    path=HERE/'data/source_alias_audit_resume01.jsonl';before=sha(path)
    expected={'delta':31567,'growth':0};counts={'delta':0,'growth':0};hits=0
    for line in path.read_bytes().splitlines(keepends=True):
        assert line.endswith(b'\n'),'Incomplete tail must be quarantined before checkpoint'
        r=json.loads(line);s=r['source'];assert r['source_row']==expected[s]
        expected[s]+=1;counts[s]+=1;hits+=bool(r['conservative_target_hit'])
    assert sha(path)==before and counts=={'delta':1864,'growth':0}
    if (HERE/'RESUME_01_PAUSE_RECEIPT.json').exists():
        sealed=load(HERE/'RESUME_01_PAUSE_RECEIPT.json')
        assert sealed['source_log_sha256']==before
        assert sealed['private_checkpoint_sha256']==sha(HERE/'data/RESUME_01_CHECKPOINT.json')
        print(json.dumps({'status':'EXISTING_CHECKPOINT_VERIFIED_UNCHANGED','persisted_rows':33431,'remaining_rows':14049}))
        return
    progress=load(HERE/'data/RESUME_01_PROGRESS.json')
    private={'stop':'USER_POWER_OFF_CTRL_C_SESSION_EXIT1','source_log_sha256':before,
             'next_rows':expected,'new_rows_persisted_by_source':counts,
             'original_cached_rows':31567,'total_persisted_rows':31567+sum(counts.values()),
             'remaining_rows':47480-31567-sum(counts.values()),'resume_source_sha256':sha(HERE/'resume_01.py'),
             'freeze_sha256':sha(HERE/'RESUME_01_FREEZE.json'),'all_persisted_json_lines_complete':True}
    save(HERE/'data/RESUME_01_CHECKPOINT.json',private)
    public={k:v for k,v in private.items() if k not in ('next_rows',)}
    public.update(status='PAUSED_INCOMPLETE_FOR_USER_POWER_OFF',utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  observed_new_conservative_matching_rows=hits,
                  historical_completed_cpu_seconds=591.375,
                  last_measured_resume_cpu_seconds=progress['new_phase_cpu_seconds'],
                  final_resume_cpu_seconds=None,final_cpu_exact_measurement_available=False,
                  G0_passed=False,T_Bstar_status='UNKNOWN',
                  private_checkpoint_sha256=sha(HERE/'data/RESUME_01_CHECKPOINT.json'))
    save(HERE/'RESUME_01_PAUSE_RECEIPT.json',public);print(json.dumps(public))
if __name__=='__main__':main()
