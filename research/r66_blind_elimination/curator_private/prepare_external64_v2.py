"""Curator-only selection on observed R10 metadata, never model outcomes."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,re,hashlib,secrets,collections
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd,numpy as np,pyarrow as pa
from scipy.optimize import linear_sum_assignment
pa.set_cpu_count(1);pa.set_io_thread_count(1)
P=Path(__file__).resolve().parent;HERE=P.parent;ROOT=HERE.parents[1]
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
OUT=HERE/'external_panel'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def stable(s):return hashlib.sha256(('R66-external64-selection-v1|'+s).encode()).hexdigest()
assert (OUT/'superseded_v1/ARCHIVE_MANIFEST.json').exists()
assert read(OUT/'safe_manifest.json').get('artifact_version',1)==1, 'Do not replace v2 frozen panel'
OUT.mkdir(exist_ok=True)
manifest=read(R10/'upload/panel_manifest.json')
for f in ('queries.parquet','labels.json'):assert sha(R10/'upload'/f)==manifest['files'][f]
labels=read(R10/'upload/labels.json');ld={x['molecule_id']:x for x in labels}
queries=pd.read_parquet(R10/'upload/queries.parquet')
train=pd.read_parquet(R10/'cache/public_neural/molecules.parquet')
official=pd.read_parquet(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',columns=['metric_key'])
msg=set(read(R10/'cache/msg_excluded_keys.json')['keys'])
keys={x['key'] for x in labels}
assert not keys & set(train.key) and not keys & set(official.metric_key) and not keys & msg
elements=lambda s:set(re.findall('[A-Z][a-z]?',s))
tfreq=collections.Counter(e for f in train.formula for e in elements(f))
rare_elements={e for e in set.union(*(elements(x['formula']) for x in labels)) if tfreq[e]/len(train)<.01}
removed_metal_ids={x['molecule_id'] for x in labels if elements(x['formula'])&{'Na','Mg','Fe'}}
alias_report=read(P/'R10_REFERENCE_ALIAS_AUDIT_INTERNAL.json')
alias_excluded={x['original_query_id'] for x in alias_report['hits']}
assert len(removed_metal_ids)==3
excluded=removed_metal_ids|alias_excluded
labels=[x for x in labels if x['molecule_id'] not in excluded]
rare_elements-={'Na','Mg','Fe'}
nn=read(P/'R10_STRUCTURE_RARITY_INTERNAL.json')
assert nn['reference_rows']==276510
dist={r['molecule_id']:r['max_train_tanimoto'] for r in nn['rows']}
extreme=sorted([x['molecule_id'] for x in labels if elements(x['formula'])&rare_elements],key=stable)
assert len(extreme)==7
moderate=sorted([x['molecule_id'] for x in labels if elements(x['formula'])&{'P','Br'} and x['molecule_id'] not in extreme],key=stable)
enriched=extreme+moderate
assert len(enriched)<=32
remaining=sorted([x['molecule_id'] for x in labels if x['molecule_id'] not in enriched],key=lambda m:(dist[m],stable(m)))
novel=remaining[:32-len(enriched)]
enriched+=novel
controls=sorted([x['molecule_id'] for x in labels if x['molecule_id'] not in enriched
    and not elements(x['formula'])&(rare_elements|{'P','Br'}) and .65<=dist[x['molecule_id']]<.95],key=stable)
assert len(controls)>=32
adductmass={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
meta={}
for mid,g in queries.groupby('molecule_id',sort=False):
    meta[mid]={'mass':float(np.median([float(r.precursor_mz)-adductmass[r.adduct] for r in g.itertuples()])),
       'adducts':set(g.adduct),'modes':set(g.ionization_mode),'instruments':set(g.instrument_type),'views':len(g)}
def jacc(a,b):return 1-len(a&b)/len(a|b)
def cost(a,b):
    x,y=meta[a],meta[b]
    return 8*abs(np.log(x['mass']/y['mass']))+2*jacc(x['adducts'],y['adducts'])+10*jacc(x['modes'],y['modes'])+10*jacc(x['instruments'],y['instruments'])+.2*abs(np.log(x['views']/y['views']))
costs=np.array([[cost(a,b) for b in controls] for a in enriched])
rr,cc=linear_sum_assignment(costs)
assert np.array_equal(rr,np.arange(32))
matched=[controls[i] for i in cc]
selected=enriched+matched
assert len(set(selected))==64
opaque={m:'R66Q_'+secrets.token_hex(10) for m in selected}
q=queries[queries.molecule_id.isin(selected)].copy()
original_sids=q.spectrum_id.tolist()
sids={s:'R66S_'+secrets.token_hex(12) for s in original_sids}
q.molecule_id=q.molecule_id.map(opaque);q.spectrum_id=q.spectrum_id.map(sids)
q=q.sort_values(['molecule_id','spectrum_id'],kind='stable').reset_index(drop=True)
q.to_parquet(OUT/'queries.parquet',index=False)
pd.DataFrame({'molecule_id':sorted(opaque.values()),'smiles':['']*64}).to_csv(OUT/'sample.csv',index=False)
role={m:'element_extreme' for m in extreme};role.update({m:'P_or_Br' for m in moderate});role.update({m:'structurally_distant' for m in novel});role.update({m:'matched_control' for m in matched})
private=[]
for m in selected:
    private.append({'case_id':opaque[m],'original_query_id':m,'true_key':ld[m]['key'],'true_smiles':ld[m]['smiles'],
        'true_formula':ld[m]['formula'],'selection_role':role[m],'nearest_admitted_train_tanimoto':dist[m],
        'scaffold':ld[m]['scaffold'],'source_original_label':ld[m]})
save(P/'EXTERNAL64_ANSWERS_DO_NOT_OPEN_BEFORE_FREEZE.json',{'utc':datetime.now(timezone.utc).isoformat(),'cases':private,
    'matched_pairs':[[opaque[a],opaque[b]] for a,b in zip(enriched,matched)],'source_spectrum_mapping':sids})
def desc(ids):
    masses=np.array([meta[m]['mass'] for m in ids]);d=np.array([dist[m] for m in ids])
    return {'n':len(ids),'observed_neutral_mass_quantiles':np.quantile(masses,[0,.25,.5,.75,1]).tolist(),
        'nearest_train_tanimoto_quantiles':np.quantile(d,[0,.25,.5,.75,1]).tolist(),
        'element_counts':dict(collections.Counter(e for m in ids for e in elements(ld[m]['formula']))),
        'views':sum(meta[m]['views'] for m in ids)}
massdiff=np.array([abs(meta[a]['mass']-meta[b]['mass']) for a,b in zip(enriched,matched)])
massrelative=np.array([abs(meta[a]['mass']/meta[b]['mass']-1) for a,b in zip(enriched,matched)])
sourcefiles=[R10/'upload/panel_manifest.json',R10/'upload/queries.parquet',R10/'upload/labels.json',R10/'cache/public_neural/molecules.parquet',R10/'cache/msg_excluded_keys.json',P/'R10_REFERENCE_ALIAS_AUDIT_INTERNAL.json',OUT/'COMPOSITION_SUPPORT_AUDIT.json',OUT/'REFERENCE_ALIAS_AUDIT.json',ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',P/'R10_STRUCTURE_RARITY_INTERNAL.json',Path(__file__)]
report={'utc':datetime.now(timezone.utc).isoformat(),'status':'FROZEN_BEFORE_NEW_BASELINE_PREDICTIONS',
    'artifact_version':2,'n_queries':64,'n_spectra':len(q),'query_sha256':sha(OUT/'queries.parquet'),'sample_sha256':sha(OUT/'sample.csv'),
    'composition_support_audit_sha256':sha(OUT/'COMPOSITION_SUPPORT_AUDIT.json'),'alias_audit_sha256':sha(P/'R10_REFERENCE_ALIAS_AUDIT_INTERNAL.json'),'reference_alias_audit_sha256':sha(OUT/'REFERENCE_ALIAS_AUDIT.json'),'reference_alias_overlap':0,'aliases_excluded_before_selection':len(alias_excluded),'disconnected_salt_or_metal_representations_excluded':3,'query_columns':list(q.columns),'train_identity_overlap':0,'neural_manifest_identity_overlap':0,'msg_identity_overlap':0,
    'selection':{'extreme_element_count':len(extreme),'P_or_Br_count':len(moderate),'low_train_similarity_count':len(novel),'matched_control_count':32,
        'extreme_definition':'contains element in <1% of public neural structure manifest','extreme_elements':sorted(rare_elements),
        'structural_definition':'lowest maximum Morgan radius2/4096/no-chirality Tanimoto to 276510 admitted official-train representations, remaining fixed hash ties',
        'controls_definition':'no extreme elements/P/Br, nearest-train Tanimoto in [0.65,0.95); mass/adduct/mode/instrument/views minimum-cost matching',
        'old_predictions_used':False,'old_failure_selection':False,'all_cases_previously_observed_R10_development':True},
    'aggregate_enriched':desc(enriched),'aggregate_controls':desc(matched),
    'matching':{'median_absolute_mass_difference_da':float(np.median(massdiff)),'max_absolute_mass_difference_da':float(massdiff.max()),
        'median_relative_mass_difference':float(np.median(massrelative)),'pairs_within10pct_mass':int((massrelative<=.1).sum()),
        'same_adduct_set':sum(meta[a]['adducts']==meta[b]['adducts'] for a,b in zip(enriched,matched)),
        'same_polarity_set':sum(meta[a]['modes']==meta[b]['modes'] for a,b in zip(enriched,matched)),
        'same_instrument_set':sum(meta[a]['instruments']==meta[b]['instruments'] for a,b in zip(enriched,matched))},
    'instrument_spectra_counts':q.instrument_type.value_counts().to_dict(),'spectra_with_usable_ev':sum(len(v)>0 for v in q.collision_energy_ev),
    'private_answers_commitment_sha256':sha(P/'EXTERNAL64_ANSWERS_DO_NOT_OPEN_BEFORE_FREEZE.json'),
    'source_pins':{p.relative_to(ROOT).as_posix():sha(p) for p in sourcefiles},
    'limitations':['Observed external development, not fresh confirmation and not previously evaluated with exact .480.',
        'Training exclusion is verified for documented identity manifests only, not every opaque public weight.',
        'No usable collision energies; primarily Orbitrap, not test timsTOF.',
        'Rarity is descriptive composition/distance, not proof of low model accuracy or molecular novelty.',
        'Admitted training reference excludes unsupported representations; nearest-neighbor distances are relative to that reference.',
        'Three disconnectable Na/Mg/Fe representations were removed before prediction; B/I/Si covalent rarity retained.',
        'Do not condition candidate pools on true structure, formula or curator group.',
        'Only after exact .480 outcomes may curator select anonymous failures plus controls for manual review; do not reveal answers before frozen top25.'],
    'sealed_reserves_opened':False,'NIST_used':False,'training':False,'GPU_used':False,'new_baseline_run':False}
save(OUT/'safe_manifest.json',report)
print(json.dumps({k:report[k] for k in ('status','n_queries','n_spectra','selection','aggregate_enriched','aggregate_controls','matching','instrument_spectra_counts','spectra_with_usable_ev')},indent=2))
