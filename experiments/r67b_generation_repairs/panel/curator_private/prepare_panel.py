"""Custodian only. Do not expose values or mappings to blinded analysts."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,hashlib,secrets,collections,sys,shutil,time
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq,pyarrow.dataset as ds
from rdkit import Chem,rdBase,RDLogger
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
PRIVATE=Path(__file__).resolve().parent;PANEL=PRIVATE.parent;ROOT=PANEL.parents[2]
sys.path.insert(0,str(ROOT/'tools'));from metric_key import metric_key,metric_smiles
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(v):return hashlib.sha256(str(v).encode()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def toplain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return v
assert not(PANEL/'safe_manifest.json').exists(),'Frozen selection already exists'
assert rdBase.rdkitVersion=='2026.03.3'
assert sha(PANEL/'PROTOCOL.txt')=='71562d7b8bf679c507f3219d35913bda30bf16da1f16fd3b335725a8ede867fa'
t=time.monotonic()
save(PRIVATE/'PRESELECTION_RECEIPT.json',{'utc':utc(),'protocol_sha256':sha(PANEL/'PROTOCOL.txt'),
    'selection_started':False,'predictions_read':False,'sealed_reserves_read':False})
fields=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
npdf=ds.dataset(ROOT/'data/train.parquet',format='parquet').to_table(columns=['normalized_smiles','inchikey14',*fields],
    filter=ds.field('ingest_lib')=='enveda-np-examples',use_threads=False).to_pandas(use_threads=False)
sourcepath=ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet'
aliaspath=ROOT/'experiments/r27_fragment_presence_student/sources/structures.parquet'
lookuppath=ROOT/'experiments/r61_full_base_bridge96/upload/reference_identity_lookup.parquet'
source=pd.read_parquet(sourcepath,columns=['normalized_smiles','inchikey14','metric_key'])
alias=pd.read_parquet(aliaspath,columns=['inchikey14','scorer_key','identity_group','scaffold_group'])
assert alias.groupby('inchikey14').identity_group.nunique().max()==1
rawmap=alias.drop_duplicates('inchikey14').set_index('inchikey14')
source['group']=source.inchikey14.map(rawmap.identity_group);assert source.group.notna().all()
source['group']=source.group.astype(int).astype(str)
smi2key=source.set_index('normalized_smiles').metric_key.to_dict()
npdf['key']=npdf.normalized_smiles.map(smi2key);assert npdf.key.notna().all()
npdf['group']=npdf.inchikey14.map(rawmap.identity_group);assert npdf.group.notna().all()
npdf['group']=npdf.group.astype(int).astype(str)
npdf['scaffold_group']=npdf.inchikey14.map(rawmap.scaffold_group);assert npdf.scaffold_group.notna().all()
valid=[]
for r in npdf.itertuples():
    mz=np.asarray(r.ms2_mzs,dtype=float);it=np.asarray(r.ms2_normalized_intensities,dtype=float);ce=np.asarray(r.collision_energy_ev,dtype=float)
    assert len(mz)==len(it)
    clean=int((np.isfinite(mz)&np.isfinite(it)&(mz>10)&(mz<float(r.precursor_mz)-1.5)&(it>0)).sum())
    valid.append(r.instrument_type=='timsTOF' and r.adduct=='[M+H]+' and r.ionization_mode=='positive'
        and np.isfinite(r.precursor_mz) and r.precursor_mz>0 and len(ce)==1 and np.isfinite(ce[0]) and ce[0]>0
        and r.collision_energy_orig_units=='eV' and clean>=5)
usable=npdf[np.array(valid,bool)].copy()
eligible=[]
for key,g in usable.groupby('key',sort=False):
    energies={float(a[0]) for a in g.collision_energy_ev}
    assert g.group.nunique()==1 and g.scaffold_group.nunique()==1
    if len(energies)>=3:
        eligible.append({'key':key,'group':g.group.iloc[0],'scaffold_group':int(g.scaffold_group.iloc[0]),
            'smiles':g.normalized_smiles.iloc[0],'raw_key':g.inchikey14.iloc[0]})
eligible.sort(key=lambda x:digest('R67B-NP20-67002|'+x['key']))
assert len(eligible)==99,'Reconcile revised qualification before selection'
chosen=[];seen=set()
for x in eligible:
    if x['scaffold_group'] in seen:continue
    chosen.append(x);seen.add(x['scaffold_group'])
    if len(chosen)==20:break
assert len(chosen)==len(seen)==20
withheld=sorted(chosen,key=lambda x:digest('R67B-WITHDRAW12-67002|'+x['key']))[:12]
withdrawn_keys={x['key'] for x in withheld};control_keys={x['key'] for x in chosen}-withdrawn_keys
opaque={x['key']:'R67Q_'+secrets.token_hex(10) for x in chosen}
records=[];private=[];dedup_count=0
for x in chosen:
    assert metric_key(x['smiles'])==x['key']
    g=usable[usable.key==x['key']]
    seen_measurements=set();source_views=[]
    for _,r in g.iterrows():
        obs={k:toplain(r[k]) for k in fields}
        sig=digest(json.dumps({k:obs[k] for k in ['ms2_mzs','ms2_normalized_intensities','adduct','precursor_mz','collision_energy_ev']},sort_keys=True,allow_nan=False))
        if sig in seen_measurements:dedup_count+=1;continue
        seen_measurements.add(sig)
        sid='R67S_'+secrets.token_hex(12)
        records.append({'molecule_id':opaque[x['key']],'spectrum_id':sid,**obs})
        source_views.append({'spectrum_id':sid,'source_observation_sha256':sig})
    assert len({float(r['collision_energy_ev'][0]) for r in records if r['molecule_id']==opaque[x['key']]})>=3
    private.append({'case_id':opaque[x['key']],**x,'structure_withdrawn':x['key'] in withdrawn_keys,'source_views':source_views})
records.sort(key=lambda r:(r['molecule_id'],r['spectrum_id']))
schema=pq.ParquetFile(ROOT/'data/test.parquet').schema_arrow.remove_metadata()
pq.write_table(pa.Table.from_pylist(records,schema=schema),PANEL/'queries.parquet')
pd.DataFrame({'molecule_id':sorted(opaque.values()),'smiles':['']*20}).to_csv(PANEL/'sample.csv',index=False)
save(PRIVATE/'answers_DO_NOT_OPEN_BEFORE_FREEZE.json',{'utc':utc(),'cases':private})

# Global alias closure; never output any query->key mapping in the mask payload.
groups={x['group'] for x in withheld};keys=set(withdrawn_keys);original_groups=set(groups)
changed=True
while changed:
    before=(len(groups),len(keys))
    matched=source.group.isin(groups)|source.metric_key.isin(keys)
    groups.update(source.loc[matched,'group']);keys.update(source.loc[matched,'metric_key'])
    changed=before!=(len(groups),len(keys))
blocked=source[source.group.isin(groups)].copy()
rawkeys=set(blocked.inchikey14);smis=set(blocked.normalized_smiles);variant_keys=set(keys)
for row in blocked.itertuples(index=False):
    assert metric_key(row.normalized_smiles)==row.metric_key
    mol=Chem.MolFromSmiles(row.normalized_smiles);Chem.RemoveStereochemistry(mol)
    variants={row.normalized_smiles,Chem.MolToSmiles(mol),metric_smiles(row.normalized_smiles)}
    for s in variants:
        assert s
        k=metric_key(s);assert k
        variant_keys.add(k);smis.add(s)
        raw=Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14];assert raw;rawkeys.add(raw)
extra=source[source.metric_key.isin(variant_keys)&~source.group.isin(groups)]
assert len(extra)==0,'Alias serialization extends unknown group; stop before upload'
alias_g=alias[alias.identity_group.astype(str).isin(groups)]
rawkeys.update(alias_g.inchikey14);variant_keys.update(alias_g.scorer_key)
assert not(control_keys&variant_keys)
assert not {x['group'] for x in chosen if x['key'] in control_keys}&groups
maskdir=PRIVATE/'mask_payload';maskdir.mkdir(exist_ok=False)
shutil.copyfile(lookuppath,maskdir/'reference_identity_lookup.parquet')
lookup=pd.read_parquet(maskdir/'reference_identity_lookup.parquet')
tokens={digest(g) for g in groups}
assert set(lookup.loc[lookup.metric_key.isin(keys),'group_token'])==tokens
mask={'protocol':'R67B_GENERATION_RECOVERY_MASK_V1','query_count':20,'withdrawn_count':12,'control_count':8,
    'group_count':len(groups),'forbidden_metric_keys':sorted(variant_keys),'forbidden_raw_keys':sorted(rawkeys),
    'blocked_group_tokens':sorted(tokens),'forbidden_smiles_sha256':sorted(digest(s) for s in smis),
    'scope':'RECOVERY_REFERENCES_POOLS_SEEDS_CACHES_ONLY','allow_legitimate_generated_targets':True,
    'query_to_identity_mapping_included':False,'metric_identity':'stereo removed, canonical tautomer, InChIKey14; no desalting',
    'near_isomer_similarity_is_not_identity_exclusion':True}
save(maskdir/'reference_mask.json',mask)

neuralpath=ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet'
msgpath=ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json'
neural=pd.read_parquet(neuralpath,columns=['key','split']);nsplit=neural.set_index('key').split.to_dict()
msg=set(read(msgpath)['keys']);allkeys={x['key'] for x in chosen}
train_keys=set(source.metric_key)
sourcepins={p.relative_to(ROOT).as_posix():sha(p) for p in [PANEL/'PROTOCOL.txt',Path(__file__),sourcepath,aliaspath,lookuppath,neuralpath,msgpath]}
sourceschema=pq.ParquetFile(ROOT/'data/train.parquet')
report={'utc':utc(),'status':'PANEL_READY_RUNTIME_MASK_NOT_YET_VERIFIED','n_queries':20,'n_spectra':len(records),
    'eligible_identities':len(eligible),'eligible_scaffold_groups':len({x['scaffold_group'] for x in eligible}),'selected_scaffold_groups':20,
    'withdrawn_count':12,'control_count':8,'seed':67002,'deduplicated_identical_observations':dedup_count,
    'selection_uses_previous_predictions':False,'rare_element_selection':False,'source':'public enveda-np-examples timsTOF',
    'quality':'[M+H]+ positive, >=5 clean fragment peaks, >=3 distinct positive single-record CE values in eV',
    'query_columns':schema.names,'query_sha256':sha(PANEL/'queries.parquet'),'sample_sha256':sha(PANEL/'sample.csv'),
    'protocol_sha256':sha(PANEL/'PROTOCOL.txt'),'private_answers_commitment_sha256':sha(PRIVATE/'answers_DO_NOT_OPEN_BEFORE_FREEZE.json'),
    'mask_payload':{'reference_mask_relative_path':'curator_private/mask_payload/reference_mask.json','reference_mask_sha256':sha(maskdir/'reference_mask.json'),
        'lookup_relative_path':'curator_private/mask_payload/reference_identity_lookup.parquet','lookup_sha256':sha(maskdir/'reference_identity_lookup.parquet'),
        'identity_groups_before_closure':len(original_groups),'identity_groups_after_closure':len(groups),'blocked_source_structures':len(blocked),
        'forbidden_metric_key_count':len(variant_keys),'forbidden_raw_key_count':len(rawkeys),'explicit_smiles_variant_count':len(smis),
        'controls_intersect_forbidden_identity':False,'query_to_identity_mapping_included':False,'runtime_channel_mask_verified':False},
    'exposure_aggregate':{'official_train_identities':len(allkeys&train_keys),'sanpier_manifest_identities':len(allkeys&set(nsplit)),
        'sanpier_old_validation_identities':sum(nsplit.get(k)=='validation' for k in allkeys),'sanpier_final_refit_exposed':True,
        'MSG_identities':len(allkeys&msg),'public_ranker_and_threshold_development_exposed':True,
        'full_unknown_pretraining_exclusion_claimed':False},
    'source_pins':sourcepins,'source_train_file':{'path':'data/train.parquet','rows':sourceschema.metadata.num_rows,
        'bytes':(ROOT/'data/train.parquet').stat().st_size,'sha256':sha(ROOT/'data/train.parquet')},
    'limitations':['Procedurally blind mechanism audit, not true class3 generalization.','Weights/rankers/development exposed to public NP identities.',
        'Mask is a custodian contract; every runtime retrieval channel still requires verification.',
        'Global identity mask must not reject legitimate generated target structures.',
        'No formula oracle or answer-guided seed choice is supplied.'],
    'training':False,'GPU':False,'submission':False,'other_reserves_read':False,'seconds':time.monotonic()-t}
save(PANEL/'safe_manifest.json',report)
print(json.dumps({k:report[k] for k in ['status','n_queries','n_spectra','eligible_identities','eligible_scaffold_groups','selected_scaffold_groups','withdrawn_count','control_count','deduplicated_identical_observations','mask_payload','exposure_aggregate','seconds']},indent=2))
