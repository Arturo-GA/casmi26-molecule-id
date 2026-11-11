"""Descriptive audit summaries and resource estimate; no new experiment."""
import sys,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
assert c.read(R/'REVIEW_AUDIT.json')['status']=='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL'
assert not(R/'POSTREVIEW.json').exists()
events=[c.c.json.loads(v) for v in (R/'training.jsonl').read_text().splitlines()]
train={n:{m:dict(first100=float(np.mean([v['arms'][n][m] for v in events[:100]])),
    last100=float(np.mean([v['arms'][n][m] for v in events[-100:]]))) for m in ('pair_ranking_loss','replay_ranking_loss','teacher_kl','logit_drift')} for n in NEW_ARMS}
cases=pd.read_parquet(D/'cases.parquet');pairs=pd.read_parquet(D/'pairs.parquet')
frame=cases.merge(pairs.drop(columns=['qa','qb']),on='pair',validate='many_to_one').sort_values('case').reset_index(drop=True)
table=pd.read_csv(R/'per_pair_case.csv');summary={}
for label,mask in dict(shared_tims=(frame.setting=='shared')&frame.matched_tims,
    close20=(frame.setting=='shared')&frame.matched_tims&(frame.tanimoto>=.65),
    same_scaffold37=(frame.setting=='shared')&frame.matched_tims&frame.same_scaffold).items():
    sub=table[table.case.isin(frame[mask].case)];base=sub[sub.arm=='baseline'].sort_values('case').both_correct.to_numpy()
    for arm in ARMS:
        own=sub[sub.arm==arm].sort_values('case').both_correct.to_numpy()
        summary[f'{label}/{arm}']=dict(n=len(base),baseline_both=int(base.sum()),both_correct=int(own.sum()),
            newly_correct=int(((own>0)&(base==0)).sum()),newly_wrong=int(((own==0)&(base>0)).sum()))
rows=np.union1d(np.load(E/'cache_rows.npy'),np.load(R/'cache_rows.npy'));offsets=np.load(c.R32/'data/offsets.npy',mmap_mode='r')
lengths=offsets[rows+1]-offsets[rows];blocks=(lengths+127)//128
size=int((lengths.sum()+blocks.sum())*320*4);dense=int(blocks.sum()*129*320*4);free=shutil.disk_usage(c.ROOT).free
resources=dict(scope='Estimate only, no allocation or new training',unique_fit_spectra=len(rows),peaks=int(lengths.sum()),blocks=int(blocks.sum()),
    local_prefix_valid_tokens_fp32_bytes=size,local_prefix_padded_fp32_bytes=dense,free_bytes=free,
    free_after_compact_prefix_gib=(free-size)/1024**3,margin_floor_gib=20,
    note='Does not include all future outputs or gradient-memory requirements; preflight remains mandatory')
out=dict(utc=c.utc(),training_descriptive_only=train,pair_counts=summary,next_local_layer_resource_estimate=resources,
    no_models_changed=True,no_new_experiment=True,results_sha256=c.sha(R/'RESULTS.json'),script_sha256=c.sha(Path(__file__)))
c.save(R/'POSTREVIEW.json',out);print(c.c.json.dumps(out),flush=True)
