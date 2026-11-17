"""Opaque dictionary-only composition census; never opens IDs/status/SMILES tier."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import collections as C
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=HERE.parent/'g0_canonical_feasibility_20261116'
sys.path.insert(0,str(HERE.parent/'msn_supervision_20261116'))
import census as common
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem,__version__
from rdkit.Chem import rdMolDescriptors
from formula_parser import classify,signature,self_checks

CPU0,WALL0=time.process_time(),time.monotonic()
DICT_N=2844546
DICT_BYTES=DICT_N*64
BYTE_CAP=1_000_000_000
ID_STATUS_BYTES=529377445
TARGET_SHA='b0c143cd87f863ccf6c8b83544b6f8188a21d0852d6b543181ef94680629a666'
RECORD_SHA='3186c1ea7b26e295d6455f7d1e135a88af0acdefe59bbf163f390e42e769c3f7'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def guard(previous_cpu=0.):
    m=common.Mem();m.cb=ctypes.sizeof(m)
    assert common.meminfo(common.handle,ctypes.byref(m),m.cb)
    assert m.peak_ws<1_800_000_000,'memory cap'
    assert time.process_time()-CPU0+previous_cpu<1190,'CPU cap'
    return m.peak_ws

def heavy_signature(mol):
    counts=C.Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum()!=1)
    assert 0 not in counts,'unsupported atom'
    return tuple(sorted(counts.items()))

def main():
    assert __version__=='2026.03.3'
    (HERE/'data').mkdir(parents=True,exist_ok=True)
    receipt=load(HERE/'DICTIONARY_DOWNLOAD.json')
    assert receipt['version']==13 and receipt['dataset']=='dmitriigluzdov/casmi26-pubchem-popularity-prior'
    assert receipt['ranges']==[{'file':'fingerprints-000.bin','start':128,'stop':182051072,
                               'column':'formula_dictionary','expected_total_bytes':6042670344}]
    assert receipt['file_bytes']==DICT_BYTES and receipt['phase_charged_body_bytes']<=BYTE_CAP
    assert receipt['target_rows_read']==0 and receipt['fingerprint_payload_read'] is False
    dictionary=HERE/receipt['output_path']
    assert dictionary.resolve().is_relative_to((HERE/'data').resolve())
    assert dictionary.stat().st_size==DICT_BYTES and sha(dictionary)==receipt['observed_sha256']
    previous_cpu=float(receipt['resources']['cpu_seconds_process'])
    guard(previous_cpu)
    target_path=HERE.parent/'g0_remaining_catalogues_20261116/data/target_membership_remaining_catalogues.parquet'
    record_path=HERE.parent/'external_census_20261116/identity_audit/data/identity_records.parquet'
    assert sha(target_path)==TARGET_SHA and sha(record_path)==RECORD_SHA
    index_path=SOURCE/'data/INDEX.json';index=load(index_path)
    dictionary_spec=index['collections']['pubchem']['formula_dictionary']
    assert dictionary_spec=={'file':'fingerprints-000.bin','offset':128,'dtype':'|S64','shape':[DICT_N],'order':'C'}
    helper=ROOT/'tools/metric_key.py'
    audit_summary=load(HERE.parent/'external_census_20261116/identity_audit/summary.json')
    assert sha(helper)==audit_summary['pins']['tools\\metric_key.py']['sha256']
    manifest={'phase':'before_target_formula_and_dictionary_value_inspection',
              'code_sha256':sha(__file__),'parser_sha256':sha(HERE/'formula_parser.py'),
              'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'download_receipt_sha256':sha(HERE/'DICTIONARY_DOWNLOAD.json'),
              'dictionary_sha256':receipt['observed_sha256'],'target_sha256':TARGET_SHA,'record_sha256':RECORD_SHA,
              'index_sha256':sha(index_path),'helper_sha256':sha(helper),'rdkit':__version__,
              'synthetic_checks':self_checks()}
    assert not (HERE/'DICTIONARY_FREEZE.json').exists(),'No repetition without explicit technical amendment'
    save(HERE/'DICTIONARY_FREEZE.json',manifest)
    targets=pq.read_table(target_path,columns=['raw_key14','local_metric_key14'],
                          filters=[('any_remaining_catalogue_present','=',False)]).to_pylist()
    assert len(targets)==20 and len({r['raw_key14'] for r in targets})==20
    by_raw={r['raw_key14']:r for r in targets}
    rows=pq.read_table(record_path,columns=['raw_key14','local_metric_key14','smiles','exact_smiles_sha256'],
                       filters=[('raw_key14','in',list(by_raw))]).to_pylist()
    assert set(r['raw_key14'] for r in rows)==set(by_raw)
    unique={r['smiles']:(r['exact_smiles_sha256'],r['raw_key14'],r['local_metric_key14']) for r in rows}
    target_sigs=C.defaultdict(set);aliases=[]
    for smiles,(expected,key,mk) in unique.items():
        assert hashlib.sha256(smiles.encode()).hexdigest()==expected
        assert mk==by_raw[key]['local_metric_key14'] and metric_key(smiles)==mk
        mol=Chem.MolFromSmiles(smiles);assert mol is not None
        sig=heavy_signature(mol)
        formula=rdMolDescriptors.CalcMolFormula(mol,separateIsotopes=False)
        assert signature(formula)==sig,'target atom count/formula parser disagreement'
        target_sigs[key].add(sig)
        aliases.append({'raw_key14':key,'local_metric_key14':mk,'exact_smiles_sha256':expected,
                        'signature':json.dumps(sig,separators=(',',':'))})
        guard(previous_cpu)
    assert set(target_sigs)==set(by_raw) and all(len(v)==1 for v in target_sigs.values())
    signatures={next(iter(v)) for v in target_sigs.values()}
    sig_to_keys=C.defaultdict(set)
    for key,sigs in target_sigs.items():sig_to_keys[next(iter(sigs))].add(key)
    per_target_counts=C.Counter()
    pq.write_table(pa.Table.from_pylist(aliases),HERE/'data/target_signature_aliases.parquet',compression='zstd')
    flags_path=HERE/'data/dictionary_flags.npy'
    flags=np.lib.format.open_memmap(flags_path,mode='w+',dtype=np.uint8,shape=(DICT_N,))
    arr=np.memmap(dictionary,mode='r',dtype='S64',shape=(DICT_N,))
    counts=C.Counter();progress=0
    for start in range(0,DICT_N,8192):
        stop=min(start+8192,DICT_N);raw=arr[start:stop].tobytes()
        block=np.zeros(stop-start,dtype=np.uint8)
        for local in range(stop-start):
            code,sig=classify(raw[local*64:(local+1)*64],signatures)
            block[local]=code;counts[code]+=1
            if code==1:
                for key in sig_to_keys[sig]:per_target_counts[key]+=1
        flags[start:stop]=block
        if stop-progress>=500000:
            progress=stop
            print(json.dumps({'phase':'dictionary_scan','entries_processed':stop,'cpu_seconds':time.process_time()-CPU0}),flush=True)
        guard(previous_cpu)
    flags.flush();del flags,arr
    assert sum(counts.values())==DICT_N
    assert set(counts)<={0,1,2,4,8,16,32}
    private_counts=[{'raw_key14':r['raw_key14'],'local_metric_key14':r['local_metric_key14'],
                     'matching_formula_dictionary_ids':per_target_counts[r['raw_key14']]} for r in targets]
    pq.write_table(pa.Table.from_pylist(private_counts),HERE/'data/target_dictionary_counts.parquet',compression='zstd')
    unknown=sum(v for k,v in counts.items() if k not in (0,1))
    selected=int(counts[1])+unknown
    bytes_received=int(receipt['phase_received_body_bytes'])
    bytes_charged=int(receipt['phase_charged_body_bytes'])
    result={'status':'DICTIONARY_CENSUS_ONLY_NO_MEMBERSHIP_DECISION','source_version':13,
            'target_identities':20,'target_exact_smiles_aliases':len(unique),'target_selected_records':len(rows),
            'target_unique_heavy_signatures':len(signatures),'target_direct_key_and_formula_checks':True,
            'dictionary_entries':DICT_N,'dictionary_known_nonmatching':int(counts[0]),
            'dictionary_matching_signature_ids':int(counts[1]),'dictionary_unknown_ids':unknown,
            'dictionary_possible_ids':selected,'dictionary_possible_fraction':selected/DICT_N,
            'anomalies':{label:int(counts[code]) for code,label in ((2,'empty'),(4,'unknown_grammar'),(8,'full64_without_nul'),(16,'nonzero_after_nul'),(32,'non_ascii'))},
            'targets_with_at_least_one_matching_dictionary_id':sum(v>0 for v in per_target_counts.values()),
            'row_frequency_not_observed':True,'possible_row_count_safe_bounds':[0,105875489],
            'ids_status_next_bytes_exact':ID_STATUS_BYTES,'received_bytes_phase':bytes_received,
            'charged_bytes_phase':bytes_charged,'budget_bytes_cap':BYTE_CAP,'remaining_bytes_cap':BYTE_CAP-bytes_charged,
            'remaining_after_ids_status_without_overhead':BYTE_CAP-bytes_charged-ID_STATUS_BYTES,
            'ids_status_fit_remaining_byte_cap':bytes_charged+ID_STATUS_BYTES<=BYTE_CAP,
            'IDs_status_read':False,'pubchem_smiles_read':False,'row_membership_determined':False,
            'G0_passed':False,'T_Bstar_status':'UNKNOWN','new_training':False,'new_scores':False,
            'flags_sha256':sha(flags_path),'private_aliases_sha256':sha(HERE/'data/target_signature_aliases.parquet'),
            'private_counts_sha256':sha(HERE/'data/target_dictionary_counts.parquet'),
            'freeze_sha256':sha(HERE/'DICTIONARY_FREEZE.json'),
            'resources':{'curator_cpu_seconds':time.process_time()-CPU0,'prior_download_cpu_seconds':previous_cpu,
                         'phase_cpu_seconds':time.process_time()-CPU0+previous_cpu,'wall_seconds':time.monotonic()-WALL0,
                         'peak_working_set_bytes':guard(previous_cpu),'cpu_cores':1,'gpu_hours':0,'cloud_usd':0},
            'limitations':['Only dictionary selection; no source-row frequency or identity membership',
                          'Unknown/truncated entries retained as possible','Formula-ID-SMILES alignment independently unclosed',
                          'Index-relative diagnostics only; no C/T/L natural or B* absence certification']}
    save(HERE/'DICTIONARY_CENSUS.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
