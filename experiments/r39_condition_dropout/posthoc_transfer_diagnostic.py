"""Descriptive only: is the neural-alone transfer limited as well as fusion?"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
from evaluate import compare,summary
import numpy as np
assert read(HERE/'checks/completed_cpu_audit.json')['status']=='PASS_CPU_AUDIT'
assert read(HERE/'checks/completed_gpu_audit.json')['status']=='PASS_GPU_REPLAY_AND_MEAN'
current=load_npz(HERE/'evaluation/external_metrics.npz');old=load_npz(R37/'evaluation/per_query.npz')
rows=current['evaluation_rows'];np.testing.assert_array_equal(rows,old['evaluation_rows'])
pools=read(R37/'inputs/candidate_pools.json');labels={v['molecule_id']:v for v in read(R10/'upload/labels.json')}
groups=np.array([labels[pools[q]['molecule_id']]['scaffold'] for q in rows]);drop=current['solo_condition_dropout'][rows]
original=old['solo_fp'][rows,:4];control=current['solo_clean_continue'][rows]
report=dict(status='POSTHOC_DESCRIPTIVE_NO_SELECTION',utc=utc(),queries=384,
    original_R34_solo=summary(original),clean_continue_solo=summary(control),condition_dropout_solo=summary(drop),
    versus_original_R34_solo=compare(drop,original,groups),versus_clean_continue_solo=compare(drop,control,groups),
    caveat='Not preregistered confirmatory contrast; same previously observed external panel. No weights, routing or predictions changed.',
    sources={str(p.relative_to(ROOT)):sha(p) for p in (HERE/'evaluation/external_metrics.npz',R37/'evaluation/per_query.npz',R10/'upload/labels.json')},
    script_sha256=sha(__file__))
save(HERE/'evaluation/posthoc_solo_transfer.json',report)
log('POSTHOC_NEURAL_TRANSFER',versus_initial=report['versus_original_R34_solo']['mrr25'],versus_control=report['versus_clean_continue_solo']['mrr25'])
