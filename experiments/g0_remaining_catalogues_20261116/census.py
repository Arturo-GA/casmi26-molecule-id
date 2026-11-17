"""Curator-only conservative identity intersection; never model evaluation."""
from __future__ import annotations
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from safe_metadata import read_restricted
DATA=HERE/'data';MEMBERSHIP=ROOT/'data/external/pubchem_membership_20261116/target_membership_all_raw_sources.parquet'
SPECS=[
 ('engine2_coconut','assets','coconut-casmi26-candidates/coco_meta.pkl',['keys'],['C']),
 ('engine2_pubchemlite','assets','casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_meta.pkl',['keys'],['C']),
 ('engine2_bio','assets','casmi-chebi-lmsd-structures/bio_meta.pkl',['keys'],['C']),
 ('engine2_bio_parquet','assets','casmi-chebi-lmsd-structures/bio_structures.parquet',['inchikey14'],['C']),
 ('base_pool','assets','casmi26-v2-pool/pool_meta.parquet',['key'],['C']),
 ('base_train_structs','assets','casmi26-v2-pool/train_structs.parquet',['inchikey14','key','rawkey'],['C','T_visible_exposure_only']),
 ('natural_products','np','natural_products.parquet',['ik14','scorer_key'],['C']),
 ('natural_product_joins','np','candidate_joins.parquet',['ik14','scorer_key'],['C']),
 ('external_coverage','np','external_reference_spectra/external_structure_coverage.parquet',['scorer_key'],['C','L_accessible']),
 ('external_sid_links','np','external_reference_spectra/external_scorer_sid_links.parquet',['scorer_key','library_key'],['C','L_accessible']),
 ('external_quality','np','external_reference_spectra/external_record_quality.parquet',['scorer_key'],['C','L_accessible']),
 ('external_additions','np','external_reference_spectra/external_candidate_additions.parquet',['scorer_key'],['C','L_accessible'])]

def normalize(value):
    if value is None:return None
    if isinstance(value,bytes):value=value.decode('ascii')
    if not isinstance(value,str):raise TypeError('Unexpected nonstring identity field')
    if re.fullmatch('[A-Z]{14}',value):return value
    if re.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]',value):return value[:14]
    raise ValueError('Unexpected key format; no implicit prefix extraction')

def main():
    started=limits.utc();resource=limits.resource_limits();cpu0=time.process_time();wall0=time.monotonic()
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    provenance=json.loads((HERE/'PROVENANCE_VALIDATION.json').read_text())
    assert provenance['status']=='actual_mount_provenance_verified'
    pin={(r['label'],r['file_name']):r for r in provenance['files']}
    contract=dict(created_utc=started,source_columns=[dict(source=n,label=l,file_name=f,columns=c,roles=r) for n,l,f,c,r in SPECS],
      script_sha256=limits.digest(Path(__file__)),protocol_sha256=limits.digest(HERE/'PROTOCOL.txt'),
      amendment_sha256=limits.digest(HERE/'TECHNICAL_AMENDMENT_01.txt'),
      provenance_sha256=limits.digest(HERE/'PROVENANCE_VALIDATION.json'),schema_sha256=limits.digest(HERE/'schemas.json'))
    assert not (HERE/'CENSUS_CONTRACT.json').exists(),'Preserve census freeze'
    (HERE/'CENSUS_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n',encoding='utf-8')
    previous=pq.read_table(MEMBERSHIP,use_threads=False).to_pylist();assert len(previous)==112
    targets=[r for r in previous if not r['all_three_any_present']];assert len(targets)==21
    raw=[r['raw_key14'] for r in targets];metric=[r['local_metric_key14'] for r in targets]
    assert len(set(raw))==len(set(metric))==21
    raw_set=set(raw);metric_set=set(metric);union_targets=raw_set|metric_set
    output=dict(raw_key14=raw,local_metric_key14=metric)
    all_raw=set();all_metric=set();per_source=[];bio_pairs=None;np_pairs=None;parity={}
    for name,label,file,columns,roles in SPECS:
        path=DATA/label/file;assert limits.digest(path)==pin[(label,file)]['file_sha256']
        if path.suffix=='.pkl':
            obj,ops=read_restricted(path);source={c:obj[c] for c in columns};nrows=len(obj['keys'])
            assert len(obj['keys'])==len(obj['smiles'])
            if name=='engine2_bio':bio_pairs=list(zip(obj['keys'],obj['smiles']))
        else:
            read_columns=list(columns)
            if name=='engine2_bio_parquet':read_columns+=['smiles']
            table=pq.read_table(path,columns=read_columns,use_threads=False);nrows=len(table);source=table.to_pydict()
            if name=='engine2_bio_parquet':
                parity['bio_pickle_parquet_key_smiles_exact_row_order']=bio_pairs==list(zip(source['inchikey14'],source['smiles']))
                assert parity['bio_pickle_parquet_key_smiles_exact_row_order']
                bio_pairs=None
            if name=='natural_products':np_pairs=list(zip(source['ik14'],source['scorer_key']))
            if name=='natural_product_joins':
                parity['natural_products_joins_identity_columns_exact_row_order']=np_pairs==list(zip(source['ik14'],source['scorer_key']))
                assert parity['natural_products_joins_identity_columns_exact_row_order'];np_pairs=None
        hits=set();col_results={}
        for col in columns:
            values=set();nulls=0
            for value in source[col]:
                k=normalize(value)
                if k is None:nulls+=1
                else:values.add(k)
            matching=values&union_targets;hits|=matching
            col_results[col]=dict(rows=nrows,nonnull=nrows-nulls,nulls=nulls,unique_keys=len(values),
                targets_raw_present=len(values&raw_set),targets_metric_present=len(values&metric_set))
            del values
        rp=[k in hits for k in raw];mp=[k in hits for k in metric];ap=[a or b for a,b in zip(rp,mp)]
        output[name+'_raw_present']=rp;output[name+'_metric_present']=mp;output[name+'_any_present']=ap
        all_raw|=hits&raw_set;all_metric|=hits&metric_set
        row=dict(source=name,label=label,file_name=file,roles=roles,rows=nrows,columns=col_results,
          raw_present=sum(rp),metric_present=sum(mp),any_present_by_identity=sum(ap),
          file_sha256=pin[(label,file)]['file_sha256'],mount_hash_type=pin[(label,file)]['mount_hash_type'])
        per_source.append(row);print(json.dumps({k:row[k] for k in ['source','rows','raw_present','metric_present','any_present_by_identity']}),flush=True)
        del source
        if path.suffix=='.pkl':del obj
        else:del table
        gc.collect();limits.memory();assert time.process_time()-cpu0<=600
    r=[k in all_raw for k in raw];m=[k in all_metric for k in metric];a=[x or y for x,y in zip(r,m)]
    output['any_remaining_catalogue_raw_present']=r;output['any_remaining_catalogue_metric_present']=m
    output['any_remaining_catalogue_present']=a
    destination=DATA/'target_membership_remaining_catalogues.parquet';pq.write_table(pa.table(output),destination,compression='zstd')
    summary=dict(status='complete_partial_catalogue_filter',started_utc=started,finished_utc=limits.utc(),
      original_targets=112,prior_pubchem_union_present=91,input_remaining_targets=21,
      newly_present_raw=sum(r),newly_present_metric=sum(m),newly_present_by_identity=sum(a),
      combined_prior_and_new_present=91+sum(a),remaining_partial_absences=21-sum(a),sources=per_source,parity=parity,
      target_source_sha256=limits.digest(MEMBERSHIP),per_identity_result_sha256=limits.digest(destination),
      contract_sha256=limits.digest(HERE/'CENSUS_CONTRACT.json'),resources=resource,memory=limits.memory(),
      cpu_seconds=time.process_time()-cpu0,wall_seconds=time.monotonic()-wall0,
      data_storage_bytes=sum(p.stat().st_size for p in DATA.rglob('*') if p.is_file()),
      gpu_hours_new=0,cloud_cost_usd=0,training_performed=False,g0_passed=False,
      limitations=['Stored source keys queried by two target representations; no full source-SMILES canonicalization.',
       'Complete mount SHA17/19 and head-tail SHA2/19; no historical scored-run byte equivalence.',
       'Attached source/panel exclusions and pretrained/teacher/synthetic T remain unresolved.',
       'Absence from selected catalogues does not certify natural C or absence from every exact spectral reference L.'])
    assert summary['data_storage_bytes']<500_000_000
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['sources','limitations','resources','memory']}),flush=True)
if __name__=='__main__':main()
