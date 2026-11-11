"""Separated curator: never expose this folder before analyst prediction freeze."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json, hashlib, secrets
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent.parent
PRIVATE=HERE/'curator_private'
B=ROOT/'experiments/r61_full_base_bridge96'
C=ROOT/'experiments/r61_full_base_contract'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
assert not (HERE/'BLIND_DOSSIERS.json').exists(), 'Do not overwrite frozen sample'
runtime=read(B/'output/r61_runtime_integrity.json')
assert runtime['status']=='PASS_TECHNICAL_ONLY' and runtime['faults']==[]
assert runtime['queries']==96 and runtime['two_scorers_applied']
assert all(v['remaining_forbidden']==0 for v in runtime['reference_exclusion'].values())
manifest=read(B/'upload/launch_manifest.json')
assert sha(B/'upload/queries.parquet')==manifest['files']['queries.parquet']
assert runtime['source_sha256']==manifest['files']['public_0480.ipynb']
assert sha(B/'output/r61_baseline_0480_masked.csv')==runtime['merge']['output_sha256']
f=pd.read_csv(B/'per_query.csv')
assert len(f)==96 and (f.top1==0).sum()==4
failure=f.loc[f.top1==0,'molecule_id'].tolist()
success=f.loc[f.top1==1,'molecule_id'].tolist()
def pick(ids,n):
    return sorted(ids,key=lambda m:hashlib.sha256(('R66-fixed-selection-v1|'+m).encode()).hexdigest())[:n]
chosen=pick(failure,12)
chosen+=pick(success,len(chosen))
# Fresh random blind pseudonyms, mixing and mapping stored only in curator_private.
blind={m:'B'+secrets.token_hex(5).upper() for m in chosen}
order=sorted(chosen,key=lambda m:blind[m])
alignment=read(C/'SOURCE_ROW_ALIGNMENT.json')
roster=pd.read_parquet(ROOT/'experiments/r49_tims_public_reliability/inputs/evaluation_roster.parquet')
assert roster.outer_index.tolist()==alignment['outer_indices']
roster['molecule_id']=alignment['query_ids'];roster=roster.set_index('molecule_id')
queries=pd.read_parquet(B/'upload/queries.parquet')
baseline=pd.read_csv(B/'output/r61_baseline_0480_masked.csv').set_index('molecule_id')
allowed=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
def plain(x):
    if isinstance(x,np.ndarray): return [plain(v) for v in x.tolist()]
    if isinstance(x,np.generic): return x.item()
    return x
dossiers=[];answers=[]
for mid in order:
    spectra=[]
    for j,(_,row) in enumerate(queries[queries.molecule_id==mid].iterrows(),1):
        spectrum={'spectrum_id':f'S{j:02d}'}
        spectrum.update({k:plain(row[k]) for k in allowed})
        assert len(spectrum['ms2_mzs'])==len(spectrum['ms2_normalized_intensities'])
        spectra.append(spectrum)
    dossiers.append({'case_id':blind[mid],'spectra':spectra})
    truth=roster.loc[mid];prior=f.set_index('molecule_id').loc[mid]
    answers.append({'case_id':blind[mid],'original_query_id':mid,'true_key':truth.key,'true_smiles':truth.smiles,
        'baseline_rank':int(prior.true_rank),'baseline_top25':baseline.loc[mid,'smiles'].split(';'),
        'selected_as':'failure' if mid in failure else 'correct_control'})
save(PRIVATE/'ANSWERS_DO_NOT_OPEN_BEFORE_FREEZE.json',{'utc':datetime.now(timezone.utc).isoformat(),'cases':answers})
save(HERE/'BLIND_DOSSIERS.json',{'schema_version':1,'cases':dossiers})
source_paths=[B/'per_query.csv',B/'output/r61_runtime_integrity.json',B/'upload/launch_manifest.json',B/'upload/queries.parquet',B/'output/r61_baseline_0480_masked.csv',C/'SOURCE_ROW_ALIGNMENT.json',ROOT/'experiments/r49_tims_public_reliability/inputs/evaluation_roster.parquet']
report={'utc':datetime.now(timezone.utc).isoformat(),'status':'BLIND_DOSSIERS_FROZEN',
    'queries':len(dossiers),'spectra':sum(len(d['spectra']) for d in dossiers),
    'aggregate_selection':{'eligible_exact_full_0480_queries':96,'eligible_top1_failures':4,'selected_failures':4,'selected_correct_controls':4},
    'analyst_fields':['case_id',*allowed],'no_truth_or_baseline_order_in_dossiers':True,
    'individual_difficulty_source_and_membership_hidden':True,
    'query_only_no_candidate_injection':True,'candidate_catalogue_not_supplied':True,
    'exact_baseline_source_sha256':runtime['source_sha256'],
    'second_scorer_sha256':manifest['second_model_sha256'],
    'documentation_prior_sha256':manifest['prior_full_sha256'],
    'dossiers_sha256':sha(HERE/'BLIND_DOSSIERS.json'),
    'private_answers_commitment_sha256':sha(PRIVATE/'ANSWERS_DO_NOT_OPEN_BEFORE_FREEZE.json'),
    'source_pins':{p.relative_to(ROOT).as_posix():sha(p) for p in source_paths},
    'limits':['Observed development, with exposed public final weights; not an untouched holdout.',
        'Exact full .480 pipeline with references masked; not historical .479.',
        'Only four eligible Top1 failures; no estimate of population performance or rare chemistry.',
        'Inherited at-most-six views; no new all-record retrieval.',
        'Analyst may search independent catalogues/web; document every external source and avoid query-ID lookups.',
        'Top25 must be committed before unblinding; do not read curator_private or original source rows beforehand.'],
    'sealed_reserves_opened':False,'training':False,'gpu_used':False,'submission':False}
save(HERE/'CURATOR_REPORT.json',report)
print(json.dumps({k:report[k] for k in ('status','queries','spectra','aggregate_selection','dossiers_sha256')},indent=2))
