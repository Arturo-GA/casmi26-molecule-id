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
assert sha(PANEL/'PROTOCOL.txt')=='68362c4bbf99b4c0af1b9a91fb648e7e3c9ecafb204b09c1f973a238fb93debd'
assert sha(PANEL/'PRIOR_EXCLUSION_AUDIT.txt')=='eb7e2a46c51dadae450b6161ce776991f7453de4ae1cc54c4df74b1e85b8ccd3'
assert shutil.disk_usage(ROOT).free>=20*2**30
t=time.monotonic()
save(PRIVATE/'PRESELECTION_RECEIPT.json',{'utc':utc(),'protocol_sha256':sha(PANEL/'PROTOCOL.txt'),
    'prior_exclusion_audit_sha256':sha(PANEL/'PRIOR_EXCLUSION_AUDIT.txt'),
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
eligible.sort(key=lambda x:digest('R69_20261106|SELECT40|'+x['key']))
assert len(eligible)==99,'Reconcile revised qualification before selection'
qualified_count=len(eligible);qualified_scaffolds=len({x['scaffold_group'] for x in eligible})
# Only this already-evaluated R67B ledger is opened to enforce disjointness.
r67panel=ROOT/'experiments/r67b_generation_repairs/panel'
r67manifest=read(r67panel/'safe_manifest.json')
r67answers_path=r67panel/'curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json'
assert sha(r67answers_path)==r67manifest['private_answers_commitment_sha256']
r67cases=read(r67answers_path)['cases'];assert len(r67cases)==20
r67keys={x['key'] for x in r67cases};r67groups={str(x['group']) for x in r67cases}
r67scaffolds={int(x['scaffold_group']) for x in r67cases};assert len(r67scaffolds)==20
# This is a safe global exclusion union, not an old query-answer table.
r61dir=ROOT/'experiments/r61_full_base_bridge96/upload'
r61maskpath=r61dir/'reference_mask.json';r61manifestpath=r61dir/'launch_manifest.json'
assert sha(r61maskpath)=='9e90acb6d44f2df5d17449f8d2769ab313aa0173f95c72d77fc76e6c4048acfb'
assert sha(r61manifestpath)=='fba5fda119e35af7c49fd3d60c53f52e747ddf327077b32b2e878b6776124a75'
r61manifest=read(r61manifestpath)
assert r61manifest['files']['reference_mask.json']==sha(r61maskpath)
assert r61manifest['aggregate_library_mask_only'] is True
assert r61manifest['development_queries_previously_observed'] is True
assert r61manifest['labels_for_scoring_uploaded'] is False
r61tokens=set(read(r61maskpath)['blocked_group_tokens']);assert len(r61tokens)==312
assert r61tokens<=set(source.group.map(digest))
remaining_r67=[x for x in eligible if x['key'] not in r67keys and x['group'] not in r67groups and x['scaffold_group'] not in r67scaffolds]
remaining=[x for x in remaining_r67 if digest(x['group']) not in r61tokens]
exclusion_audit={'status':'FEASIBILITY_BEFORE_SELECTION','qualified_identities':qualified_count,
 'qualified_scaffold_groups':qualified_scaffolds,'excluded_r67_metric_or_group':sum(x['key'] in r67keys or x['group'] in r67groups for x in eligible),
 'excluded_r67_scaffold_including_identity':qualified_count-len(remaining_r67),
 'additional_r61_aggregate_groups':312,'additional_r61_eligible_exclusions':len(remaining_r67)-len(remaining),
 'remaining_identities':len(remaining),'remaining_scaffold_groups':len({x['scaffold_group'] for x in remaining}),
 'r67_panel_manifest_sha256':sha(r67panel/'safe_manifest.json'),
 'r67_already_evaluated_answers_commitment_sha256':sha(r67answers_path),
 'r61_safe_aggregate_mask_sha256':sha(r61maskpath),'r61_manifest_sha256':sha(r61manifestpath),
 'global_historical_freshness_claimed':False,'sealed_reserves_read':False,'prior_predictions_read':False}
save(PANEL/'EXCLUSION_FEASIBILITY.json',exclusion_audit)
assert len({x['scaffold_group'] for x in remaining})>=40,'Insufficient fresh scaffolds; stop, do not relax exclusions'
eligible=remaining
chosen=[];seen=set()
for x in eligible:
    if x['scaffold_group'] in seen:continue
    chosen.append(x);seen.add(x['scaffold_group'])
    if len(chosen)==40:break
assert len(chosen)==len(seen)==40
assert len({x['group'] for x in chosen})==40
withheld=sorted(chosen,key=lambda x:digest('R69_20261106|WITHDRAW24|'+x['key']))[:24]
withdrawn_keys={x['key'] for x in withheld};control_keys={x['key'] for x in chosen}-withdrawn_keys
opaque={x['key']:'R69Q_'+secrets.token_hex(10) for x in chosen}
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
        sid='R69S_'+secrets.token_hex(12)
        records.append({'molecule_id':opaque[x['key']],'spectrum_id':sid,**obs})
        source_views.append({'spectrum_id':sid,'source_observation_sha256':sig})
    assert len({float(r['collision_energy_ev'][0]) for r in records if r['molecule_id']==opaque[x['key']]})>=3
    private.append({'case_id':opaque[x['key']],**x,'structure_withdrawn':x['key'] in withdrawn_keys,'source_views':source_views})
records.sort(key=lambda r:(r['molecule_id'],r['spectrum_id']))
schema=pq.ParquetFile(ROOT/'data/test.parquet').schema_arrow.remove_metadata()
pq.write_table(pa.Table.from_pylist(records,schema=schema),PANEL/'queries.parquet')
pd.DataFrame({'molecule_id':sorted(opaque.values()),'smiles':['']*40}).to_csv(PANEL/'sample.csv',index=False)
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
mask={'protocol':'R69_GENERATION_RECOVERY_MASK_V1','query_count':40,'withdrawn_count':24,'control_count':16,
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
sourcepins={p.relative_to(ROOT).as_posix():sha(p) for p in [PANEL/'PROTOCOL.txt',PANEL/'PRIOR_EXCLUSION_AUDIT.txt',Path(__file__),sourcepath,aliaspath,lookuppath,neuralpath,msgpath,r61maskpath,r61manifestpath,r67panel/'safe_manifest.json']}
sourceschema=pq.ParquetFile(ROOT/'data/train.parquet')
report={'utc':utc(),'status':'PANEL_READY_RUNTIME_MASK_NOT_YET_VERIFIED','n_queries':40,'n_spectra':len(records),
    'eligible_identities':len(eligible),'eligible_scaffold_groups':len({x['scaffold_group'] for x in eligible}),'selected_scaffold_groups':40,
    'qualified_before_exclusions':{'identities':qualified_count,'scaffold_groups':qualified_scaffolds},
    'historical_exclusion_audit':exclusion_audit,
    'withdrawn_count':24,'control_count':16,'seed':'R69_20261106','deduplicated_identical_observations':dedup_count,
    'selection_uses_previous_predictions':False,'rare_element_selection':False,'carboxyl_or_family_enrichment':False,
    'r67_r68_metric_identity_overlap':len(allkeys&r67keys),'r67_r68_scaffold_overlap':len({x['scaffold_group'] for x in chosen}&r67scaffolds),
    'r61_r49_identity_group_overlap':sum(digest(x['group']) in r61tokens for x in chosen),
    'freshness_claim':'new identities and scaffolds relative to R67/R68; excludes312 safe R61/R49 reference groups; global historical freshness unverified','source':'public enveda-np-examples timsTOF',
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
    'limitations':['Fresh relative to R67/R68 identities/scaffolds and excluded R61/R49 groups; global historical freshness unverified.','Weights/rankers/development exposed to public NP identities; not real class3 generalization or leaderboard evidence.',
        'Mask is a custodian contract; every runtime retrieval channel still requires verification.',
        'Global identity mask must not reject legitimate generated target structures.',
        'No formula oracle or answer-guided seed choice is supplied.'],
    'training':False,'GPU':False,'submission':False,'other_reserves_read':False,'seconds':time.monotonic()-t}
assert report['r67_r68_metric_identity_overlap']==report['r67_r68_scaffold_overlap']==report['r61_r49_identity_group_overlap']==0
save(PANEL/'safe_manifest.json',report)
print(json.dumps({k:report[k] for k in ['status','n_queries','n_spectra','eligible_identities','eligible_scaffold_groups','selected_scaffold_groups','withdrawn_count','control_count','deduplicated_identical_observations','mask_payload','exposure_aggregate','seconds']},indent=2))
