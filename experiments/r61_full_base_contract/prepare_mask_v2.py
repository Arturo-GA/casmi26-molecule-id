"""Administrative alias closure only; no prediction or ranking-label join."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time,importlib.util,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem,rdBase,RDLogger
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
sys.stdout.reconfigure(encoding='utf-8')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(s):return hashlib.sha256(str(s).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def utc():return datetime.now(timezone.utc).isoformat()
def main():
    t=time.monotonic();assert not(HERE/'MASK_PREPARED.json').exists()
    assert not(HERE/'MASK_V2_RUN_RECEIPT.json').exists()
    assert shutil.disk_usage(ROOT).free/2**30>=20 and rdBase.rdkitVersion=='2026.03.3'
    save(HERE/'MASK_V2_RUN_RECEIPT.json',dict(utc=utc(),pid=os.getpid(),cpu_threads=1,model_fitting=False))
    alias_path=ROOT/'experiments/r27_fragment_presence_student/sources/structures.parquet'
    metric_path=ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet'
    roster_path=ROOT/'experiments/r49_tims_public_reliability/inputs/evaluation_roster.parquet'
    key_path=ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/metric_key.py'
    sources=[Path(__file__),HERE/'MASK_PROTOCOL.txt',HERE/'INPUT_CONTRACT.json',HERE/'SOURCE_ROW_ALIGNMENT.json',
             alias_path,metric_path,roster_path,key_path]
    pins={p.relative_to(ROOT).as_posix():sha(p) for p in sources}
    save(HERE/'MASK_V2_SOURCE_FREEZE.json',dict(utc=utc(),files=pins,administrative_identity_access=True,sealed_read=False))
    spec=importlib.util.spec_from_file_location('r61_metric',key_path);metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)
    alias=pd.read_parquet(alias_path,columns=['inchikey14','scorer_key','identity_group'])
    source=pd.read_parquet(metric_path,columns=['normalized_smiles','inchikey14','metric_key'])
    assert source.normalized_smiles.is_unique and source.metric_key.notna().all()
    # Public raw-key mapping must be unambiguous. Metric-equivalent groups close below.
    assert alias.groupby('inchikey14').identity_group.nunique().max()==1
    mapping=alias.drop_duplicates('inchikey14').set_index('inchikey14').identity_group
    source['group']=source.inchikey14.map(mapping)
    source['group']=source['group'].astype(str)
    assert source.group.notna().all()
    roster=pd.read_parquet(roster_path,columns=['outer_index','key','smiles','identity_group'])
    alignment=read(HERE/'SOURCE_ROW_ALIGNMENT.json')
    assert roster.outer_index.tolist()==alignment['outer_indices']
    assert len(roster)==312 and roster.identity_group.nunique()==312
    roster['identity_group']=roster['identity_group'].astype(str)
    groups=set(roster.identity_group);keys=set(roster.key);initial_groups=set(groups)
    for row in roster.itertuples(index=False):assert metric.metric_key(row.smiles)==row.key,'Roster identity differs on original SMILES'
    changed=True
    while changed:
        before=(len(groups),len(keys))
        matched=source.group.isin(groups)|source.metric_key.isin(keys)
        groups.update(source.loc[matched,'group']);keys.update(source.loc[matched,'metric_key'])
        changed=before!=(len(groups),len(keys))
    blocked=source.loc[source.group.isin(groups)].copy()
    assert set(blocked.metric_key)==keys
    # Check exact raw structures only in selected alias closure, not all277k anew.
    extra_smiles={};variant_keys=set(keys)
    for row in blocked.itertuples(index=False):
        actual=metric.metric_key(row.normalized_smiles)
        assert actual==row.metric_key,'Blocked raw-SMILES lookup differs; investigate before masking'
        mol=Chem.MolFromSmiles(row.normalized_smiles);Chem.RemoveStereochemistry(mol)
        variants={row.normalized_smiles,Chem.MolToSmiles(mol),metric.metric_smiles(row.normalized_smiles)}
        for value in variants:
            assert value
            k=metric.metric_key(value);assert k
            variant_keys.add(k)
            extra_smiles.setdefault(value,set()).add(str(row.group))
    # If a serialized representation reaches another known raw key/group, close it too.
    additional=source.loc[source.metric_key.isin(variant_keys)&~source.group.isin(groups)]
    assert len(additional)==0,'Representation alias expands unknown group: audit before continuing'
    row_to_query=dict(zip(alignment['source_rows'],alignment['query_indices']));wanted=set(row_to_query)
    pf=pq.ParquetFile(ROOT/'data/train.parquet');offset=0;verified=0;original_to_group=source.set_index('normalized_smiles').group.to_dict()
    group_by_query=roster.identity_group.tolist()
    for gi in range(pf.num_row_groups):
        n=pf.metadata.row_group(gi).num_rows;take=sorted(x for x in wanted if offset<=x<offset+n)
        if take:
            rows=pf.read_row_group(gi,columns=['normalized_smiles'],use_threads=False).take(pa.array([x-offset for x in take],type=pa.int64())).column(0).to_pylist()
            for rid,s in zip(take,rows):
                assert original_to_group[s]==group_by_query[row_to_query[rid]]
                verified+=1
        offset+=n
    assert verified==1393
    # Inference receives global membership only, never per-query answers.
    out=HERE/'mask_inputs';out.mkdir(exist_ok=True)
    lookup=pd.DataFrame(dict(normalized_smiles=source.normalized_smiles,group_token=source.group.astype(str).map(digest),metric_key=source.metric_key))
    pq.write_table(pa.Table.from_pandas(lookup,preserve_index=False),out/'reference_identity_lookup.parquet')
    aliases={digest(s):sorted(digest(g) for g in gs) for s,gs in extra_smiles.items()}
    keygroups={k:sorted(digest(g) for g in set(blocked.loc[blocked.metric_key.eq(k),'group'].astype(str))) for k in keys}
    for smi,gs in extra_smiles.items():
        k=metric.metric_key(smi);keygroups[k]=sorted(set(keygroups.get(k,[]))|{digest(g) for g in gs})
    mask=dict(protocol='R61_IDENTITY_GROUP_V1',query_count=312,group_count=len(groups),
        blocked_group_tokens=sorted(digest(g) for g in groups),
        explicit_smiles_aliases=aliases,metric_alias_groups={digest(k):v for k,v in keygroups.items()},
        scope='identity groups and raw metric aliases; not scaffolds; no per-query answer mapping')
    save(out/'reference_mask.json',mask)
    for rel,h in pins.items():assert sha(ROOT/rel)==h,rel
    report=dict(status='ADMINISTRATIVE_MASK_READY',utc=utc(),queries=312,selected_groups=len(initial_groups),
        groups_after_closure=len(groups),extra_groups=len(groups-initial_groups),blocked_raw_structures=len(blocked),
        blocked_metric_keys=len(keys),representation_metric_keys=len(variant_keys),explicit_representations=len(extra_smiles),
        full_lookup_structures=len(source),source_rows_verified=verified,source_lookup_provenance='E00 direct raw SMILES; selected aliases independently recomputed',
        ranking_outcomes_read=False,query_answers_used_only_for_reference_exclusion=True,sealed_reserves_opened=False,
        files={p.name:sha(p) for p in out.iterdir()},seconds=time.monotonic()-t)
    save(HERE/'MASK_PREPARED.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
