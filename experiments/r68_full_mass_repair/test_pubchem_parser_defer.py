"""Exact final public probe_one parity with a real public parser-invalid record.

No model weights, labels, real query spectra or inference are used. The logits
are fixed invented vectors; small PC_N1 exercises the original top-k branches.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
metric=load('metric_key',HERE/'revisions/v2/upload/metric_key.py')
module=load('parser_defer_tested',HERE/'pubchem_mask.py')
chem=load('exact_public_chem',ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py')
assert rdBase.rdkitVersion=='2026.03.3'
BAD='CC1=C(C=C(C=C1)N)C(=O)NC2=CC=C(C=C2)Br=C'
assert hashlib.sha256(BAD.encode()).hexdigest()=='00d24fec2ea6281007cbb139a3436281ceeb0798588d4e06de15cade59c3a8e5'
assert Chem.MolFromSmiles(BAD) is None and metric.metric_key(BAD) is None and chem.score_key(BAD) is None
raw=Chem.MolFromSmiles(BAD,sanitize=False);assert raw is not None
failure=str(Chem.SanitizeMol(raw,catchErrors=True));assert failure=='SANITIZE_PROPERTIES'
core=(ROOT/'research/r68_full_mass_repair/core_original.py').read_text(encoding='utf-8')
patch=(ROOT/'research/r68_full_mass_repair/v17_patch_original.py').read_text(encoding='utf-8')
assert hashlib.sha256(core.encode()).hexdigest()==module.SOURCE_PINS['CORE']
assert hashlib.sha256(patch.encode()).hexdigest()==module.SOURCE_PINS['V17_PATCH']
class Mask:
    def __init__(self,withdrawn=()):self.withdrawn=set(withdrawn)
    def forbidden(self,s,raw_key=''):
        key=metric.metric_key(s);assert key,module.UNKEYABLE_ASSERTION
        return s in self.withdrawn

def store(smiles,priors):
    encoded=[s.encode() for s in smiles]
    return dict(name='tier',mass=np.full(len(smiles),100.,np.float64),
      off=np.r_[0,np.cumsum([len(s) for s in encoded])].astype(np.int64),
      buf=np.frombuffer(b''.join(encoded),np.uint8).copy(),**priors)

def scope_for(smiles,priors,pop_union):
    scope={'__name__':'exact_public_probe_fixture'}
    exec(compile(core+patch,'exact_public_probe_fixture','exec'),scope)
    scope.update(PC_N1=3,_POP_LAM=0.15,_POP_UNION=pop_union,_SRC_BONUS=0.5,_SRC_BITS=1,
      _NP_BONUS=1.,_LOTUS_W=0.5,_SYN_W=0.5)
    scope['_W']=dict(chem=chem,Chem=Chem,ecfp4=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096),
      bits=np.arange(4096),raw_e=np.arange(4096),sel_e=np.arange(4096),pool_keys=set(),
      pc_stores=[store(smiles,priors)],lotus_log=lambda x:np.log1p(x),
      **{key:np.zeros(len(smiles)) for key in ('ls','lp','sm','np','lotus','syn')})
    return scope
def clean_result(result):
    mid,smiles,scores,keys,diag=result
    return mid,smiles,scores,keys,{k:v for k,v in diag.items() if k!='secs'}

passed=[];cases=0
valid=['CCO','CCC','CCCC','CCN','CC(=O)O','c1ccccc1','CCOC','CCCl']
for position in (0,3,8):
    rows=valid.copy();rows.insert(position,BAD);n=len(rows)
    priors={key:np.asarray([(i%3)*0.5 for i in range(n)],np.float32) for key in ('ls','lp','lotus','syn')}
    priors.update(sm=np.asarray([i%2 for i in range(n)],np.uint8),np=np.ones(n,np.uint8),src_observed=np.ones(n,np.uint8))
    # An invalid molecule's enormous prior must remain present but never enter top-k.
    for key in ('ls','lp','lotus','syn'):priors[key][position]=1e8
    for pop_union in (0,2):
        for tied in (True,False):
            z=np.zeros(4096,np.float32) if tied else np.sin(np.arange(4096,dtype=np.float32)*0.137)
            for withdraw in (False,True):
                blocked={'CCO'} if withdraw else set()
                keep=np.asarray([s not in blocked for s in rows])
                expected_scope=scope_for([s for s,k in zip(rows,keep) if k],{k:v[keep] for k,v in priors.items()},pop_union)
                expected=expected_scope['probe_one'](('invented',100.,z))
                actual_scope=scope_for(rows,priors,pop_union);original_probe=actual_scope['probe_one'];events=[]
                module.install_worker(actual_scope,mask=Mask(blocked),sink=events.append)
                assert actual_scope['probe_one'] is original_probe,'Pickled function identity changed'
                actual=actual_scope['probe_one'](('invented',100.,z))
                assert clean_result(actual)==clean_result(expected),(position,pop_union,tied,withdraw)
                assert BAD not in actual[1] and all(Chem.MolFromSmiles(s) is not None for s in actual[1])
                assert not blocked.intersection(actual[1])
                assert events[0]['parser_invalid_deferred']==1 and events[0]['removed']==int(withdraw)
                returned,aligned=actual_scope['_window_bundle'](100.)
                assert returned==[s for s,k in zip(rows,keep) if k]
                for key in priors:assert np.array_equal(aligned[key],priors[key][keep])
                cases+=1
passed.append('24_exact_final_public_probe_cases_numerically_identical_excluding_elapsed_seconds')
passed.append('ties_and_non_ties_pop_union_on_off_invalid_position_valid_identity_withdrawal')
passed.append('row_prior_and_probe_function_identity_preserved')
passed.append('original_parser_reject_never_emitted_and_withdrawn_never_emitted')

# Extend the same exact-component proof to all five public malformed records
# found by CPU diagnostics, including two from an uncommitted partial window.
anomaly_path=HERE/'cpu_pubchem_preflight/output_v2/r68_pubchem_invalid_candidates_v2.jsonl'
observed=[json.loads(line) for line in anomaly_path.read_text().splitlines() if line]
assert len(observed)==5 and len({r['smiles_sha256'] for r in observed})==5
all_bad=[]
for item in observed:
    value=item['smiles']
    assert hashlib.sha256(value.encode()).hexdigest()==item['smiles_sha256']
    assert Chem.MolFromSmiles(value) is None and metric.metric_key(value) is None and chem.score_key(value) is None
    all_bad.append(value)
assert BAD in all_bad
for malformed in ([x] for x in all_bad if x!=BAD):
    for tied in (True,False):
        for withdraw in (False,True):
            rows=valid[:3]+malformed+valid[3:];n=len(rows)
            priors={key:np.arange(n,dtype=np.float32) for key in ('ls','lp','lotus','syn')}
            priors.update(sm=np.ones(n,np.uint8),np=np.ones(n,np.uint8),src_observed=np.ones(n,np.uint8))
            for key in ('ls','lp','lotus','syn'):priors[key][3]=1e8
            blocked={'CCO'} if withdraw else set();keep=np.asarray([s not in blocked for s in rows])
            z=np.zeros(4096,np.float32) if tied else np.sin(np.arange(4096,dtype=np.float32)*0.137)
            ref=scope_for([s for s,k in zip(rows,keep) if k],{k:v[keep] for k,v in priors.items()},2)
            expected=ref['probe_one'](('invented',100.,z))
            actual_scope=scope_for(rows,priors,2);events=[]
            module.install_worker(actual_scope,mask=Mask(blocked),sink=events.append)
            actual=actual_scope['probe_one'](('invented',100.,z))
            assert clean_result(actual)==clean_result(expected)
            assert events[0]['parser_invalid_deferred']==1 and not set(malformed).intersection(actual[1])
            cases+=1
for tied in (True,False):
    for withdraw in (False,True):
        rows=valid[:3]+all_bad+valid[3:];n=len(rows)
        priors={key:np.arange(n,dtype=np.float32) for key in ('ls','lp','lotus','syn')}
        priors.update(sm=np.ones(n,np.uint8),np=np.ones(n,np.uint8),src_observed=np.ones(n,np.uint8))
        for key in ('ls','lp','lotus','syn'):priors[key][3:8]=1e8
        blocked={'CCO'} if withdraw else set();keep=np.asarray([s not in blocked for s in rows])
        z=np.zeros(4096,np.float32) if tied else np.sin(np.arange(4096,dtype=np.float32)*0.137)
        ref=scope_for([s for s,k in zip(rows,keep) if k],{k:v[keep] for k,v in priors.items()},2)
        expected=ref['probe_one'](('invented',100.,z))
        actual_scope=scope_for(rows,priors,2);events=[]
        module.install_worker(actual_scope,mask=Mask(blocked),sink=events.append)
        actual=actual_scope['probe_one'](('invented',100.,z))
        assert clean_result(actual)==clean_result(expected)
        assert events[0]['parser_invalid_deferred']==5 and not set(all_bad).intersection(actual[1])
        cases+=1
passed.append('all_five_observed_public_invalid_records_individually_and_together_exact_parity')

# Strict boundaries: no blanket None/error/bytes exemption, no policy in fillers.
for values,kwargs in [(['*'],dict(defer_public_parser_rejects=True)),
    ([BAD],{}),([BAD],dict(stage='dreams_mass_fill_before_selection',defer_public_parser_rejects=True)),
    ([BAD.encode()],dict(defer_public_parser_rejects=True)),([b'CCC'],dict(defer_public_parser_rejects=True))]:
    try:module.filter_bundle(values,{},mask=Mask(),sink=lambda x:None,**kwargs)
    except AssertionError:pass
    else:raise AssertionError('Unsafe boundary accepted')
class FaultMask:
    def forbidden(self,s,raw_key=''):raise AssertionError('unrelated mask bug')
try:module.filter_bundle([BAD],{},mask=FaultMask(),sink=lambda x:None,defer_public_parser_rejects=True)
except AssertionError as e:assert str(e)=='unrelated mask bug'
else:raise AssertionError('Unrelated error swallowed')
passed.append('parseable_none_bytes_other_assertions_and_non_pubchem_channels_fail_closed')
report=dict(status='PASS_EXACT_PUBLIC_PROBE_PARITY',cases=cases,tests=passed,rdkit=rdBase.rdkitVersion,
 public_candidate_sha256=hashlib.sha256(BAD.encode()).hexdigest(),reproduced_failure=failure,
 all_observed_public_invalid_sha256=[r['smiles_sha256'] for r in observed],
 public_anomaly_records_sha256=hashlib.sha256(anomaly_path.read_bytes()).hexdigest(),
 public_parser_reject=True,public_score_key_none=True,metric_key_none=True,
 production_PC_N1_changed=False,test_PC_N1=3,fixed_invented_logits=True,models_loaded=False,
 real_queries_or_labels_loaded=False,source_sha256=module.SOURCE_PINS,
 pubchem_mask_sha256=hashlib.sha256((HERE/'pubchem_mask.py').read_bytes()).hexdigest(),
 test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(HERE/'checks/PUBCHEM_PARSER_DEFER_TESTS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
