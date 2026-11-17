"""Aggregate audit from frozen curator artifacts; no recanonicalization."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ARROW_NUM_THREADS'):os.environ[name]='1'
import collections as C
import hashlib,json,re,sys,time
from pathlib import Path
CPU0=time.process_time();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2;CONTROLS=limits.resource_limits()
import pyarrow.parquet as pq
TOKEN=re.compile(r'[A-Z]{14}\Z')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    summary=load(HERE/'SUMMARY.json');freeze=load(HERE/'FREEZE.json')
    assert sha(HERE/'curate.py')==freeze['code_sha256']
    assert sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256']
    assert sha(HERE/'FREEZE.json')==summary['freeze_sha256']
    path=HERE/'data/source_alias_audit.jsonl';assert sha(path)==summary['source_audit_sha256']
    targetpath=HERE/'data/target_membership_supplement_canonical.parquet'
    assert sha(targetpath)==summary['target_output_sha256']
    targets=pq.read_table(targetpath).to_pylist();assert len(targets)==20
    aliases={s:{kind:set() for kind in ('published','derived_raw','direct_metric')} for s in ('delta','growth')}
    counts={s:C.Counter() for s in aliases};prior=summary['resources']['phase_cpu_seconds']
    for line in path.open(encoding='utf-8'):
        r=json.loads(line);s=r['source'];assert s in aliases
        assert r['source_row']==counts[s]['examined_rows'];counts[s]['examined_rows']+=1
        counts[s][r['state']]+=1
        for kind in aliases[s]:
            value=r[kind];assert value is None or TOKEN.fullmatch(value)
            if value is not None:aliases[s][kind].add(value)
        counts[s]['metric_unknown_rows']+=r['direct_metric'] is None
        counts[s]['published_unknown_rows']+=r['published'] is None
        counts[s]['derived_raw_unknown_rows']+=r['derived_raw'] is None
        counts[s]['published_vs_raw_discrepancy_rows']+=bool(r['published'] and r['derived_raw'] and r['published']!=r['derived_raw'])
        counts[s]['published_vs_metric_discrepancy_rows']+=bool(r['published'] and r['direct_metric'] and r['published']!=r['direct_metric'])
        hit=any({t['raw_key14'],t['local_metric_key14']}&{r[k] for k in aliases[s] if r[k]} for t in targets)
        assert hit==r['conservative_target_hit'];counts[s]['conservative_target_matching_rows']+=hit
    assert sum(c['examined_rows'] for c in counts.values())==summary['examined_rows']
    assert summary['examined_rows']+summary['unexamined_unknown_rows']==47480
    for s,c in counts.items():
        expected=summary['source_counts'][s]
        for key,value in c.items():assert expected[key]==value
        assert expected['examined_rows']+expected['unexamined_unknown_rows']==expected['source_rows']
        assert expected['direct_metric_distinct']==len(aliases[s]['direct_metric'])
    for target in targets:
        tokens={target['raw_key14'],target['local_metric_key14']}
        for s in aliases:
            for tname,tcol in (('raw','raw_key14'),('metric','local_metric_key14')):
                for kind,values in aliases[s].items():assert target[f'{s}_{tname}_vs_{kind}']==(target[tcol] in values)
            assert target[f'{s}_canonical_match']==(target['local_metric_key14'] in aliases[s]['direct_metric'])
            assert target[f'{s}_conservative_alias_match']==any(tokens&values for values in aliases[s].values())
        assert target['canonical_match']==any(target[f'{s}_canonical_match'] for s in aliases)
        assert target['conservative_alias_match']==any(target[f'{s}_conservative_alias_match'] for s in aliases)
        assert target['remaining_partial_absence']==(not target['conservative_alias_match'])
        assert target['T_Bstar_status']=='UNKNOWN'
    for key,value in summary['target_counts'].items():assert value==sum(r[key] for r in targets)
    assert not summary['G0_passed'] and not summary['C_T_L_global_absence_certified']
    cpu=time.process_time()-CPU0;assert prior+cpu<600
    out={'status':'PASS_ARTIFACT_AUDIT','source_rows':47480,'examined_rows':summary['examined_rows'],
         'unexamined_unknown_rows':summary['unexamined_unknown_rows'],'target_rows':20,
         'summary_sha256':sha(HERE/'SUMMARY.json'),'target_output_sha256':sha(targetpath),
         'code_sha256':sha(__file__),'no_recanonicalization':True,'models_or_spectra_read':False,
         'resources':{'validation_cpu_seconds':cpu,'prior_phase_cpu_seconds':prior,
                      'total_phase_cpu_seconds':prior+cpu,**limits.memory(),**CONTROLS},'G0_passed':False}
    (HERE/'VALIDATION.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))

if __name__=='__main__':main()
