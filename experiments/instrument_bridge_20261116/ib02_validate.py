"""Independent row-lineage, scope and arithmetic verification; no extra scores."""
import collections
import json
import math
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'data/ib02'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from metadata_census import ce_info,clean
cpu=time.process_time();limits.resource_limits()
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
s=json.loads((OUT/'selection.json').read_text());a=json.loads((OUT/'audit.json').read_text());scores=json.loads((OUT/'per_pair_scores.json').read_text())
summary=json.loads((HERE/'IB02_summary.json').read_text());freeze=json.loads((HERE/'IB02_SCORE_FREEZE.json').read_text())
assert limits.digest(OUT/'per_pair_scores.json')==freeze['scores_sha256']
aliases={r['source_smiles']:r['metric_key14'] for r in pq.read_table(HERE/'data/selected_identity_aliases.parquet',columns=['source_smiles','metric_key14'],use_threads=False).to_pylist()}
pairs=pq.read_table(HERE/'data/canonical_pair_metadata.parquet',use_threads=False).to_pylist()
fit={r['metric_key14'] for r in pairs if r['prospective_split']=='fit'};held={r['metric_key14'] for r in pairs if r['prospective_split']=='heldout'}
assert not fit&held
required={int(k) for k in s['rows']};seen=set();position=0
columns=['normalized_smiles','ingest_lib','instrument_type','adduct','ionization_mode','precursor_mz','collision_energy_ev']
f=pq.ParquetFile(ROOT/'data/train.parquet')
for batch in f.iter_batches(batch_size=32768,columns=columns,use_threads=False):
 ids=sorted(r for r in required if position<=r<position+len(batch))
 if ids:
  for rid,r in zip(ids,batch.take(pa.array([r-position for r in ids],type=pa.int32())).to_pylist()):
   stored=s['rows'][str(rid)];key=aliases[r['normalized_smiles']]
   assert key==stored['metric_key14'] and key in fit and key not in held
   assert stored['source']==clean(r['ingest_lib']) and stored['instrument']==clean(r['instrument_type'])
   assert stored['adduct']==clean(r['adduct']) and stored['polarity']==clean(r['ionization_mode'])
   assert stored['precursor_mz']==r['precursor_mz']==a['rows'][str(rid)]['precursor_mz']
   assert ce_info(r['collision_energy_ev'])[2]==stored['ce_ev'];seen.add(rid)
 position+=len(batch)
assert seen==required
precursor_gaps=[]
for p in s['pairs']:
 source=s['rows'][str(p['source_row'])];target=s['rows'][str(p['target_row'])]
 assert source['metric_key14']==target['metric_key14']==p['metric_key14']
 assert not source['tims'] and target['tims'] and source['adduct']==target['adduct'] and source['polarity']==target['polarity']
 delta=abs(source['ce_ev']-target['ce_ev']);assert (delta<=2)==(p['arm']=='comparable')
 precursor_gaps.append(abs(source['precursor_mz']-target['precursor_mz'])/source['precursor_mz']*1e6)
 if p['wrong_source_row'] is not None:
  wrong=s['rows'][str(p['wrong_source_row'])]
  assert wrong['metric_key14']!=source['metric_key14']
  assert all(wrong[k]==source[k] for k in ['source','instrument','adduct','polarity'])
  assert abs(wrong['ce_ev']-source['ce_ev'])<=2
  assert abs(wrong['precursor_mz']-source['precursor_mz'])/source['precursor_mz']<=20e-6+1e-12
for r in scores:
 if r['status']!='valid':continue
 assert 0<=r['target_intensity_coverage']<=1+1e-10
 assert abs(r['reweighting_cosine_ceiling']**2-r['target_intensity_coverage'])<1e-10
 assert r['original_cosine']<=r['reweighting_cosine_ceiling']+1e-10
 assert abs(sum(r['unmatched_target_l1'])-r['target_unreachable_intensity'])<1e-10
 assert r['target_unmatched_peaks']+r['coverage_matched_peaks']==r['target_peaks']
 for side in ['source','target']:assert abs(sum(r[side+'_precursor_profile'].values())-1)<1e-10
 assert a['pairs'][2*r['pair_index']+(r['kind']=='wrong')]['included']
for label,stat in summary['summaries'].items():
 rep,kind,arm=label.split('|');rr=[r for r in scores if r['representation']==rep and r['kind']==kind and r['arm']==arm and r['status']=='valid']
 assert len(rr)==len({r['metric_key14'] for r in rr})==stat['valid_identities']
 for name,value in stat['values'].items():assert abs(sum(r[name] for r in rr)/len(rr)-value['mean'])<1e-10
result=dict(status='passed',metadata_row_lineage_verified=len(seen),fit_only=True,heldout_rows_materialized=0,
 selection_eligibility_and_incorrect_controls_verified=True,score_arithmetic_verified=True,equal_molecule_weights_verified=True,
 independent_math_review='columns_signal_audit: max target-L1 matching implies attainable free-reweighting cosine sqrt(F); separate Hungarian objectives valid.',
 precursor_metadata_diagnostic=dict(pairs=len(precursor_gaps),over20ppm=sum(x>20 for x in precursor_gaps),over100ppm=sum(x>100 for x in precursor_gaps),maximum_ppm=max(precursor_gaps)),
 no_new_score_or_parameter_selection=True,validation_cpu_seconds=time.process_time()-cpu,
 cumulative_ib02_cpu_seconds=summary['cumulative_cpu_seconds']+time.process_time()-cpu,memory=limits.memory(),
 summary_sha256=limits.digest(HERE/'IB02_summary.json'),score_sha256=limits.digest(OUT/'per_pair_scores.json'))
assert result['cumulative_ib02_cpu_seconds']<600
(HERE/'IB02_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)
