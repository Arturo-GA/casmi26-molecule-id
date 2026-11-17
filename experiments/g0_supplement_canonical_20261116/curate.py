"""Full opaque canonical census of the two pinned PubChem supplements."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[name]='1'
import collections as C
import hashlib,json,re,sys,time
from pathlib import Path
CPU0,WALL0=time.process_time(),time.monotonic()
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OLD=ROOT/'data/external/pubchem_membership_20261116'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2
RESOURCE_CONTROLS=limits.resource_limits()
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key,plain_key
from rdkit import __version__
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
TOKEN=re.compile(r'[A-Z]{14}\Z')
TARGET=ROOT/'experiments/g0_remaining_catalogues_20261116/data/target_membership_remaining_catalogues.parquet'
TARGET_SHA='b0c143cd87f863ccf6c8b83544b6f8188a21d0852d6b543181ef94680629a666'
HELPER_SHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
MANIFESTS={'delta':('MANIFEST_DELTA.json','952f5499372d2c50f463e2dd04f5622c5611ec61006cd23079a62cb016740376',36303),
           'growth':('GROWTH_MANIFEST.json','cae173a5ab7e21c4d86a57579ce1bd106f96502a11fbbac8cdf1205a07e5e73c',11177)}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def valid(key):return isinstance(key,str) and TOKEN.fullmatch(key) is not None
def token_or_none(value):
    try:value=bytes(value).decode('ascii')
    except (UnicodeDecodeError,ValueError,TypeError):return None
    return value if valid(value) else None

def main():
    assert __version__=='2026.03.3' and sha(TARGET)==TARGET_SHA
    assert sha(ROOT/'tools/metric_key.py')==HELPER_SHA
    assert not (HERE/'FREEZE.json').exists(), 'Do not overwrite an earlier census'
    dl=load(HERE/'DOWNLOADS.json');ledger=load(HERE/'DOWNLOAD_LEDGER.json')
    assert dl['status']=='COMPLETE_FOUR_PINNED_ARRAYS_NO_IDENTITY_EVALUATION'
    assert dl['version']==13 and dl['source_rows_total']==47480
    assert dl['received_body_bytes']==3260011 and dl['charged_body_bytes']==3260015
    assert dl['ledger_sha256']==sha(HERE/'DOWNLOAD_LEDGER.json')
    assert ledger['charged_body_bytes']+ledger['control_metadata_budget_reserve_bytes']<=10000000
    prior=float(dl['resources']['cpu_seconds']);download_records={r['file_name']:r for r in dl['files']}
    assert len(download_records)==4
    pinned={str(TARGET.relative_to(ROOT)):TARGET_SHA,'tools/metric_key.py':HELPER_SHA}
    sources=[]
    for source,(name,expected,n) in MANIFESTS.items():
        path=OLD/name;assert sha(path)==expected;pinned[str(path.relative_to(ROOT))]=expected
        manifest=load(path)
        files={}
        for kind in ('ik14','off','smiles'):
            filename=f'{source}_pc_{kind}.npy'
            path=(OLD if kind=='ik14' else HERE/'data')/filename
            rec=manifest['files'][filename]
            assert path.stat().st_size==rec['bytes'] and sha(path)==rec['sha256']
            if kind!='ik14':
                observed=download_records[filename]
                assert observed['sha256']==rec['sha256'] and observed['version']==13
                assert observed['bytes']==rec['bytes'] and observed['published_hash_verified']
            pinned[str(path.relative_to(ROOT))]=rec['sha256'];files[kind]=path
        sources.append((source,n,files))
    frozen={'scope':'all47480supplementrows;fixed20targets;identityonly;beforearrayvalues',
            'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
            'download_receipt_sha256':sha(HERE/'DOWNLOADS.json'),'inputs':pinned,
            'rdkit':__version__,'limits_helper_sha256':sha(Path(limits.__file__)),
            'prior_download_cpu_seconds':prior,'cpu_limit_seconds':600,
            'memory_limit_bytes':512*1024**2,'transfer_limit_bytes':10000000}
    save(HERE/'FREEZE.json',frozen)
    table=pq.read_table(TARGET,columns=['raw_key14','local_metric_key14','any_remaining_catalogue_present'])
    assert table.num_rows==21
    targets=[r for r in table.to_pylist() if not r['any_remaining_catalogue_present']]
    assert len(targets)==20
    for key in ('raw_key14','local_metric_key14'):
        assert len({r[key] for r in targets})==20 and all(valid(r[key]) for r in targets)
    aliases={source:{kind:set() for kind in ('published','derived_raw','direct_metric')} for source in MANIFESTS}
    rows_by_source={};rows_total=0;stopped=False;matched_rows=0
    output=HERE/'data/source_alias_audit.jsonl'
    with output.open('x',encoding='utf-8') as stream:
        for source,n,files in sources:
            keys=np.load(files['ik14'],mmap_mode='r',allow_pickle=False)
            off=np.load(files['off'],mmap_mode='r',allow_pickle=False)
            blob=np.load(files['smiles'],mmap_mode='r',allow_pickle=False)
            assert keys.dtype==np.dtype('S14') and keys.shape==(n,)
            assert off.dtype.str in ('<i8','<u8') and off.shape==(n+1,)
            assert blob.dtype==np.dtype('u1') and blob.ndim==1
            assert int(off[0])==0 and int(off[-1])==len(blob) and np.all(off[1:]>=off[:-1])
            counts=C.Counter({k:0 for k in ('examined_rows','metric_unknown_rows','unexamined_unknown_rows',
                                           'published_unknown_rows','derived_raw_unknown_rows',
                                           'published_vs_raw_discrepancy_rows','published_vs_metric_discrepancy_rows',
                                           'conservative_target_matching_rows','OK','EMPTY_UNKNOWN','METRIC_UNKNOWN',
                                           'DECODE_UNKNOWN','EXCEPTION_UNKNOWN')});counts['source_rows']=n
            for i in range(n):
                memory=limits.memory()
                assert memory['peak_working_set_bytes']<512*1024**2
                if stopped or prior+time.process_time()-CPU0>=590:
                    stopped=True;counts['unexamined_unknown_rows']=n-i;break
                published=token_or_none(keys[i]);raw=None;metric=None;state='OK'
                b=bytes(blob[int(off[i]):int(off[i+1])]);text_sha=hashlib.sha256(b).hexdigest()
                try:
                    text=b.decode('ascii')
                    if not text:state='EMPTY_UNKNOWN'
                    else:
                        raw=plain_key(text);metric=metric_key(text)
                        if not valid(metric):metric=None;state='METRIC_UNKNOWN'
                        if not valid(raw):raw=None
                except UnicodeDecodeError:state='DECODE_UNKNOWN'
                except Exception:state='EXCEPTION_UNKNOWN'
                values={'published':published,'derived_raw':raw,'direct_metric':metric}
                for kind,value in values.items():
                    if value:aliases[source][kind].add(value)
                counts['examined_rows']+=1;counts[state]+=1
                counts['metric_unknown_rows']+=metric is None
                counts['published_unknown_rows']+=published is None
                counts['derived_raw_unknown_rows']+=raw is None
                counts['published_vs_raw_discrepancy_rows']+=bool(published and raw and published!=raw)
                counts['published_vs_metric_discrepancy_rows']+=bool(published and metric and published!=metric)
                hit=any({r['raw_key14'],r['local_metric_key14']}&{v for v in values.values() if v} for r in targets)
                matched_rows+=hit;counts['conservative_target_matching_rows']+=hit
                stream.write(json.dumps({'source':source,'source_row':i,'text_sha256':text_sha,
                             **values,'state':state,'conservative_target_hit':hit},separators=(',',':'))+'\n')
                rows_total+=1
                if rows_total%2000==0:
                    stream.flush()
                    save(HERE/'data/PROGRESS.json',{'examined_rows':rows_total,'source':source,
                          'source_row':i,'phase_cpu_seconds':prior+time.process_time()-CPU0})
                    print(json.dumps({'phase':'supplement_canonicalization','examined_rows':rows_total,
                                      'phase_cpu_seconds':round(prior+time.process_time()-CPU0,3)}),flush=True)
            counts['unexamined_unknown_rows']+=0
            assert counts['examined_rows']+counts['unexamined_unknown_rows']==n
            counts['direct_metric_distinct']=len(aliases[source]['direct_metric'])
            rows_by_source[source]=dict(counts)
            del keys,off,blob
    outputs=[]
    for target in targets:
        r={k:target[k] for k in ('raw_key14','local_metric_key14')}
        tokens={r['raw_key14'],r['local_metric_key14']}
        for source in MANIFESTS:
            for target_name,target_col in (('raw','raw_key14'),('metric','local_metric_key14')):
                for source_name,values in aliases[source].items():
                    r[f'{source}_{target_name}_vs_{source_name}']=r[target_col] in values
            r[f'{source}_canonical_match']=r['local_metric_key14'] in aliases[source]['direct_metric']
            r[f'{source}_conservative_alias_match']=any(tokens&values for values in aliases[source].values())
        r['canonical_match']=any(r[f'{s}_canonical_match'] for s in MANIFESTS)
        r['conservative_alias_match']=any(r[f'{s}_conservative_alias_match'] for s in MANIFESTS)
        r['remaining_partial_absence']=not r['conservative_alias_match']
        r['source_unknown_rows']=sum(v['metric_unknown_rows']+v['unexamined_unknown_rows'] for v in rows_by_source.values())
        r['T_Bstar_status']='UNKNOWN';outputs.append(r)
    target_output=HERE/'data/target_membership_supplement_canonical.parquet'
    pq.write_table(pa.Table.from_pylist(outputs),target_output,compression='zstd')
    counts={key:sum(r[key] for r in outputs) for key in outputs[0] if isinstance(outputs[0][key],bool)}
    assert sha(__file__)==frozen['code_sha256'] and sha(HERE/'PROTOCOL.txt')==frozen['protocol_sha256']
    result={'status':'COMPLETE_SUPPLEMENT_CENSUS_G0_NOT_PASSED' if not stopped else 'CPU_CENSORED_PARTIAL_G0_NOT_PASSED',
            'source_rows':47480,'examined_rows':rows_total,'unexamined_unknown_rows':47480-rows_total,
            'target_identities':20,'source_counts':rows_by_source,'target_counts':counts,
            'conservative_target_matching_rows':matched_rows,'received_body_bytes':dl['received_body_bytes'],
            'charged_body_bytes':dl['charged_body_bytes'],'control_metadata_budget_reserve_bytes':dl['control_metadata_budget_reserve_bytes'],
            'G0_passed':False,'C_T_L_global_absence_certified':False,'T_Bstar_unknown_identities':20,
            'freeze_sha256':sha(HERE/'FREEZE.json'),'source_audit_sha256':sha(output),
            'target_output_sha256':sha(target_output),'resources':{'prior_download_cpu_seconds':prior,
            'curator_cpu_seconds':time.process_time()-CPU0,'phase_cpu_seconds':prior+time.process_time()-CPU0,
            'wall_seconds':time.monotonic()-WALL0,**limits.memory(),**RESOURCE_CONTROLS,'gpu_hours':0,'cloud_usd':0},
            'limits':['Only two supplements; main tier/local sources/hidden training remain separate.',
                      'Every undecodable/unscorable/unexamined row remains UNKNOWN; no empty-key matches.',
                      'Published/raw aliases conservative; metric-direct equality primary.']}
    assert result['resources']['phase_cpu_seconds']<600
    save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,
                         'detail':'Private progress retained; no chemical identity printed.'}),flush=True)
        raise SystemExit(1)
