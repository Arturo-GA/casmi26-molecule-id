"""Check census accounting/split isolation and qualify actual CE pair sources."""
import collections
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from metadata_census import UNKNOWN
cpu=time.process_time();limits.resource_limits()
import pyarrow.parquet as pq
s=json.loads((HERE/'summary.json').read_text());p=json.loads((HERE/'metadata_summary.json').read_text())
pairs=pq.read_table(DATA/'canonical_pair_metadata.parquet',use_threads=False).to_pylist()
aliases=pq.read_table(DATA/'selected_identity_aliases.parquet',use_threads=False).to_pylist()
mapping=collections.defaultdict(set)
for r in aliases:mapping[r['published_key14']].add(r['metric_key14'])
assert len(mapping)==2538 and all(len(v)==1 and None not in v for v in mapping.values())
mapping={k:next(iter(v)) for k,v in mapping.items()}
flags={'all_paired_adduct_polarity':None,'known_usable':'known_usable_both','strict_single_ev_both':'strict_single_ev_both',
 'strict_ce_exact':'exact_ce_pair','strict_ce_within2':'ce_within2','strict_ce_within5':'ce_within5',
 'strict_ce_changed_gt2':'ce_changed_gt2','exact_multi_vector':'exact_multi_vector_pair'}
for name,flag in flags.items():
 rr=pairs if flag is None else [r for r in pairs if r[flag]];expected=s['strata'][name]
 assert len(rr)==expected['groups'] and len({r['metric_key14'] for r in rr})==expected['metric_identities']
 assert len({r['scaffold_block_sha256'] for r in rr})==expected['scaffold_blocks']
 fit={r['metric_key14'] for r in rr if r['prospective_split']=='fit'};hold={r['metric_key14'] for r in rr if r['prospective_split']=='heldout'}
 assert not fit&hold
 fb={r['scaffold_block_sha256'] for r in rr if r['prospective_split']=='fit'};hb={r['scaffold_block_sha256'] for r in rr if r['prospective_split']=='heldout'}
 assert not fb&hb
assert p['historical_counts']['identity_count_reproduced'] and p['historical_counts']['identity_adduct_count_reproduced']
assert s['shared_metric_identities_within_selected_scope']==2538 and s['published_keys_changed_under_metric']==30
con=sqlite3.connect(DATA/'metadata.sqlite');groups=collections.defaultdict(list)
for k,adduct,mode,tims,ce,n,src,inst in con.execute("SELECT m.k,m.adduct,m.mode,m.tims,m.ce,m.n,m.src,m.inst FROM metadata m JOIN shared_keys s ON s.k=m.k WHERE m.usable=1 AND m.known=1 AND m.ce_kind='single' AND lower(replace(m.unit,' ',''))='ev'"):
 groups[(mapping[k],adduct,mode)].append((tims,ce,n,src,inst))
source_groups=collections.defaultdict(set);source_spectra=collections.Counter();actual_groups=collections.defaultdict(set)
for group,rows in groups.items():
 if group[1].casefold() in UNKNOWN or group[2].casefold() in UNKNOWN:continue
 tt=[r for r in rows if r[0]];nn=[r for r in rows if not r[0]]
 for t in tt:
  for n in nn:
   gap=abs(t[1]-n[1]);categories=['single_ev_both']
   if gap<=2:categories.append('ce_within2')
   if gap>2:categories.append('ce_changed_gt2')
   for category in categories:
    tag=(category,n[3],n[4],t[3],t[4]);source_groups[tag].add(group);source_spectra[tag]+=t[2]*n[2];actual_groups[category].add(group)
for category,flag in [('single_ev_both','strict_single_ev_both'),('ce_within2','ce_within2'),('ce_changed_gt2','ce_changed_gt2')]:
 assert actual_groups[category]=={(r['metric_key14'],r['adduct'],r['polarity']) for r in pairs if r[flag]}
detail=[dict(category=a,source_non_tims=b,instrument_non_tims=c,source_tims=d,instrument_tims=e,
 groups=len(v),metric_identities=len({k[0] for k in v}),spectrum_pair_combinations=source_spectra[(a,b,c,d,e)]) for (a,b,c,d,e),v in sorted(source_groups.items())]
out=dict(status='passed',source_qualified_ce_pairs=detail,identity_and_scaffold_split_disjoint=True,
 all_views_grouped_by_metric_identity=True,historical_counts_reproduced=True,selected_scope_only=True,
 source_instrument_not_causally_identifiable=True,spectrum_pair_multiplicities_are_not_independent_replicates=True,
 duplicate_ingestion_between_non_tims_sources_not_audited=True,summary_sha256=limits.digest(HERE/'summary.json'),
 pair_sha256=limits.digest(DATA/'canonical_pair_metadata.parquet'),validation_cpu_seconds=time.process_time()-cpu,
 total_analysis_cpu_seconds=s['cumulative_cpu_seconds']+time.process_time()-cpu,memory=limits.memory())
assert out['total_analysis_cpu_seconds']<900
(HERE/'VALIDATION.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k not in ['source_qualified_ce_pairs','memory']}),flush=True)
print('CE-comparable source/instrument strata',sum(r['category']=='ce_within2' for r in detail),flush=True)
