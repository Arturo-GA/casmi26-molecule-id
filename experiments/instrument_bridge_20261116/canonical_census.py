"""Canonical/scaffold census only inside the fixed published-key overlap."""
from __future__ import annotations
import collections
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data';TRAIN=ROOT/'data/train.parquet'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from metadata_census import COLS,UNKNOWN,clean,ce_info

def main():
    cpu=time.process_time();wall=time.monotonic();resources=limits.resource_limits()
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from rdkit import Chem,rdBase,RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    previous=json.loads((HERE/'metadata_summary.json').read_text());prior_cpu=previous['cpu_seconds']
    def guard():limits.memory();assert prior_cpu+time.process_time()-cpu<900,'Cumulative900s CPU ceiling'
    keys=json.loads((DATA/'shared_published_keys.json').read_text());assert len(keys)==2538
    assert hashlib.sha256('\n'.join(keys).encode()).hexdigest()==previous['shared_keyset_sha256']
    assert TRAIN.stat().st_size==previous['source']['bytes'] and TRAIN.stat().st_mtime_ns==previous['source']['mtime_ns']
    contract=dict(created_utc=limits.utc(),keyset_sha256=previous['shared_keyset_sha256'],selected_published_keys=len(keys),
        protocol_sha256=limits.digest(HERE/'PROTOCOL.txt'),amendment_sha256=limits.digest(HERE/'AMENDMENT_01.txt'),
        script_sha256=limits.digest(Path(__file__)),metadata_summary_sha256=limits.digest(HERE/'metadata_summary.json'),
        rdkit_version=rdBase.rdkitVersion,global_canonical_scope=False)
    assert not (HERE/'CANONICAL_CONTRACT.json').exists(),'Preserve phase2 freeze'
    (HERE/'CANONICAL_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n',encoding='utf-8')
    allowed=pa.array(keys);conditions=collections.Counter();selected_rows=0;exact_smiles=set()
    f=pq.ParquetFile(TRAIN)
    for batch in f.iter_batches(batch_size=32768,columns=COLS+['normalized_smiles'],use_threads=False):
        chosen=batch.filter(pc.is_in(batch.column(batch.schema.get_field_index('inchikey14')),value_set=allowed))
        for r in chosen.to_pylist():
            selected_rows+=1;smi=r['normalized_smiles'];exact_smiles.add(smi)
            src=clean(r['ingest_lib']);inst=clean(r['instrument_type']);mode=clean(r['ionization_mode']);adduct=clean(r['adduct'])
            tims=int('tims' in inst.casefold());known=int(inst.casefold() not in UNKNOWN)
            kind,sig,ce=ce_info(r['collision_energy_ev']);unit=clean(r['collision_energy_orig_units'])
            p=r['precursor_mz'];usable=int(p is not None and math.isfinite(p) and p>0 and r['num_peaks'] is not None and r['num_peaks']>0)
            conditions[(r['inchikey14'],smi,src,inst,mode,adduct,unit,kind,sig,tims,known,usable)]+=1
        guard()
    canon=rdMolStandardize.TautomerEnumerator();structures={};parse_failures=0
    for i,smi in enumerate(sorted(exact_smiles,key=lambda s:s or '')):
        mol=Chem.MolFromSmiles(smi) if smi else None
        if mol is None:structures[smi]=None;parse_failures+=1;continue
        raw=Chem.MolToInchiKey(mol)[:14];Chem.RemoveStereochemistry(mol)
        cm=canon.Canonicalize(mol);key=Chem.MolToInchiKey(cm)[:14]
        if len(key)!=14:structures[smi]=None;parse_failures+=1;continue
        scaffold=MurckoScaffold.GetScaffoldForMol(cm);scaffold_smiles=Chem.MolToSmiles(scaffold,canonical=True,isomericSmiles=False)
        structures[smi]=dict(raw_key14=raw,metric_key14=key,canonical_smiles=Chem.MolToSmiles(cm,canonical=True,isomericSmiles=False),
          scaffold=scaffold_smiles or '__ALL_ACYCLIC_EMPTY__',empty_scaffold=not bool(scaffold_smiles),
          multicomponent=len(Chem.GetMolFrags(cm))>1,heavy_atoms=cm.GetNumHeavyAtoms())
        if i%32==0:guard()
    alias_sets=collections.defaultdict(set);metric_scaffolds=collections.defaultdict(set)
    metric_sources=collections.defaultdict(set);metric_inst=collections.defaultdict(set)
    metric_sides=collections.defaultdict(set);groups=collections.defaultdict(list);alias_rows=[]
    bad_rows=raw_mismatch_rows=0
    for c,n in conditions.items():
        pub,smi,src,inst,mode,adduct,unit,kind,sig,tims,known,usable=c;st=structures[smi]
        if st is None:bad_rows+=n;continue
        key=st['metric_key14'];alias_sets[pub].add(key);metric_scaffolds[key].add(st['scaffold']);metric_sources[key].add(src)
        metric_inst[key].add(inst);metric_sides[key].add(tims);raw_mismatch_rows+=(st['raw_key14']!=pub)*n
        groups[(key,adduct,mode)].append((tims,known,usable,unit,kind,sig,n,src,inst))
    seen_aliases=set()
    for pub,smi,*rest in conditions:
        if (pub,smi) in seen_aliases:continue
        seen_aliases.add((pub,smi));st=structures[smi]
        alias_rows.append(dict(published_key14=pub,source_smiles=smi,**(st or dict(raw_key14=None,metric_key14=None,canonical_smiles=None,scaffold=None,empty_scaffold=None,multicomponent=None,heavy_atoms=None))))
    pq.write_table(pa.Table.from_pylist(alias_rows),DATA/'selected_identity_aliases.parquet',compression='zstd')
    pairs=[]
    for (key,adduct,mode),rr in groups.items():
        if {r[0] for r in rr}!={0,1}:continue
        tt=collections.Counter();oo=collections.Counter();mt=set();mo=set();valid_sides=set();unknown_ce_sides=set()
        for tims,known,usable,unit,kind,sig,n,src,inst in rr:
            if not(known and usable and adduct.casefold() not in UNKNOWN and mode.casefold() not in UNKNOWN):continue
            valid_sides.add(tims);explicit=''.join(unit.casefold().split())=='ev'
            if kind=='single' and explicit:(tt if tims else oo)[json.loads(sig)[0]]+=n
            elif kind=='multi' and explicit:(mt if tims else mo).add(sig)
            else:unknown_ce_sides.add(tims)
        gaps=[abs(a-b) for a in tt for b in oo];gap=min(gaps) if gaps else None
        weighted={str(d):sum(na*nb for a,na in tt.items() for b,nb in oo.items() if abs(a-b)<=d) for d in (0,2,5)}
        changed=sum(na*nb for a,na in tt.items() for b,nb in oo.items() if abs(a-b)>2)
        pairs.append(dict(metric_key14=key,adduct=adduct,polarity=mode,known_usable_both=valid_sides=={0,1},
          strict_single_ev_both=bool(tt and oo),min_strict_gap_ev=gap,exact_ce_pair=gap==0 if gap is not None else False,
          ce_within2=gap<=2 if gap is not None else False,ce_within5=gap<=5 if gap is not None else False,
          ce_changed_gt2=changed>0,exact_multi_vector_pair=bool(mt&mo),unknown_or_incommensurate_ce_present=bool(unknown_ce_sides),
          strict_spectrum_pairs_exact=weighted['0'],strict_spectrum_pairs_within2=weighted['2'],strict_spectrum_pairs_within5=weighted['5'],
          strict_spectrum_pairs_changed_gt2=changed,sources_tims=sorted({r[7] for r in rr if r[0]}),
          sources_non_tims=sorted({r[7] for r in rr if not r[0]}),instruments_non_tims=sorted({r[8] for r in rr if not r[0]})))
    # Union any scaffold aliases of the same metric identity. The empty scaffold
    # remains a single block, never one fake family per acyclic molecule.
    root={s:s for ss in metric_scaffolds.values() for s in ss}
    def find(x):
        while root[x]!=x:root[x]=root[root[x]];x=root[x]
        return x
    for ss in metric_scaffolds.values():
        ll=sorted(ss)
        for s in ll[1:]:
            a,b=find(ll[0]),find(s);root[max(a,b)]=min(a,b)
    block_members=collections.defaultdict(list)
    for key,ss in metric_scaffolds.items():block_members[find(sorted(ss)[0])].append(key)
    block_ids={b:hashlib.sha256(b.encode()).hexdigest() for b in block_members}
    split={b:('heldout' if int(hashlib.sha256(('IB01-scaffold-v1|'+block_ids[b]).encode()).hexdigest()[:16],16)/2**64<.2 else 'fit') for b in block_members}
    metric_block={k:b for b,kk in block_members.items() for k in kk}
    pair_table=[]
    for r in pairs:
        b=metric_block[r['metric_key14']];pair_table.append(dict(**r,scaffold_block_sha256=block_ids[b],prospective_split=split[b]))
    pq.write_table(pa.Table.from_pylist(pair_table),DATA/'canonical_pair_metadata.parquet',compression='zstd')
    def describe(flag=None):
        rr=pairs if flag is None else [r for r in pairs if r[flag]];kk={r['metric_key14'] for r in rr}
        blocks=collections.Counter(metric_block[k] for k in kk)
        sources=collections.Counter(src for k in kk for src in metric_sources[k])
        identities=collections.Counter(split[metric_block[k]] for k in kk)
        gp=collections.Counter(split[metric_block[r['metric_key14']]] for r in rr)
        empty=sum('__ALL_ACYCLIC_EMPTY__' in metric_scaffolds[k] for k in kk)
        return dict(groups=len(rr),metric_identities=len(kk),scaffold_blocks=len(blocks),nonempty_scaffold_blocks=sum(b!='__ALL_ACYCLIC_EMPTY__' for b in blocks),
          empty_scaffold_identities=empty,largest_block_identities=max(blocks.values(),default=0),largest_block_fraction=max(blocks.values(),default=0)/len(kk) if kk else None,
          prospective_split_identities=dict(identities),prospective_split_groups=dict(gp),
          prospective_split_blocks=dict(collections.Counter(split[b] for b in blocks)),sources_by_identity=dict(sources),block_sizes=sorted(blocks.values(),reverse=True))
    shared_metric={k for k,sides in metric_sides.items() if sides=={0,1}}
    source_tims={r['source']:r['rows'] for r in previous['source_instrument_rows'] if r['tims_group']}
    assert set(source_tims)<= {'enveda-180','enveda-np-examples'}
    all_aliases=[r for r in alias_rows if r['metric_key14']]
    summary=dict(status='complete_selected_scope_canonical_metadata',scope='Only variants of2538 published-overlap keys; global metric-only overlap remains unknown.',
      selected_published_keys=len(keys),selected_train_rows=selected_rows,unique_exact_smiles=len(exact_smiles),
      canonicalization_failures=parse_failures,failed_rows=bad_rows,published_rawkey_mismatch_rows=raw_mismatch_rows,
      published_keys_with_multiple_metric_identities=sum(len(v)>1 for v in alias_sets.values()),
      metric_identities_from_selected_variants=len(metric_sides),shared_metric_identities_within_selected_scope=len(shared_metric),
      published_keys_changed_under_metric=sum(any(k!=pub for k in vv) for pub,vv in alias_sets.items()),
      published_identity_adduct_polarity_groups=len(pq.read_table(DATA/'published_pair_metadata.parquet',columns=['published_key14'])),
      published_identity_adduct_polarity_distinct_keys=len(set(pq.read_table(DATA/'published_pair_metadata.parquet',columns=['published_key14']).column(0).to_pylist())),
      strata={name:describe(flag) for name,flag in [('all_paired_adduct_polarity',None),('known_usable','known_usable_both'),
        ('strict_single_ev_both','strict_single_ev_both'),('strict_ce_exact','exact_ce_pair'),('strict_ce_within2','ce_within2'),
        ('strict_ce_within5','ce_within5'),('strict_ce_changed_gt2','ce_changed_gt2'),('exact_multi_vector','exact_multi_vector_pair')]},
      comparable_and_changed_overlap_groups=sum(r['ce_within2'] and r['ce_changed_gt2'] for r in pairs),
      comparable_and_changed_overlap_identities=len({r['metric_key14'] for r in pairs if r['ce_within2'] and r['ce_changed_gt2']}),
      tims_source_rows=source_tims,tims_source_instrument_completely_confounded_with_enveda=True,
      multicomponent_exact_smiles=sum(r['multicomponent'] for r in structures.values() if r),
      source_and_instrument_effect_identifiable=False,independent_of_base_training=False,
      observed_spectra_scored=False,learner_trained=False,gpu=False,cloud_cost_usd=0,
      cpu_seconds=time.process_time()-cpu,cumulative_cpu_seconds=prior_cpu+time.process_time()-cpu,
      wall_seconds=time.monotonic()-wall,resources=resources,memory=limits.memory(),
      contract_sha256=limits.digest(HERE/'CANONICAL_CONTRACT.json'),
      canonical_pair_sha256=limits.digest(DATA/'canonical_pair_metadata.parquet'),alias_sha256=limits.digest(DATA/'selected_identity_aliases.parquet'))
    guard();(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['resources','strata']}),flush=True)
    for k,v in summary['strata'].items():print(json.dumps(dict(stratum=k,**{a:b for a,b in v.items() if a not in ['block_sizes','sources_by_identity']})),flush=True)
if __name__=='__main__':main()
