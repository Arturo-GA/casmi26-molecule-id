"""R68 frozen paired full-pipeline audit. Never run before both root freeze notices."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, hashlib, json, math, sys
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import pandas as pd
import pyarrow as pa
from rdkit import Chem, rdBase
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
ARMS=('baseline_observer','mass_delta_only')
SCOPE='FULL0480_RETRIEVAL_WITHDRAWAL_DEVELOPMENT_PANEL'
SOURCE='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN='d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
GENERATION_PATCH='2da6c1d804127652286107c799870fe54850119486b1a3d802567ebda7004c0a'
ENGINE2_FREEZE='22c04c3a2ef82a5f38f7ecfa91e0a0e21f3a5598b20af1668e432361504d83cf'
ENGINE2_CACHE='0d38ac95cd94473e6c8d61575164bba35d19fa0174484e947bf3ffb3d0d5f191'
ENGINE2_ORIGINAL_CELL='90af83b179e38273c2a3e7f6bd6719f3dabc062404f87c06b09664926f5a519e'
ENGINE2_COMPUTATION_CELL='c23c5db7871786d6d4adca03ee2209f34ad8c22f2e2791f13c6a1e745ae17651'
ENGINE2_COMPUTATION_MANIFEST='9bcb1446571ec9fc7ed35f723186614128ae33a1246652d9cf721e805068966f'
ENGINE2_CACHED_FILES={
    'eng_lists.json':'engine2_cached_lists.json','r68_engine2_mask.json':'engine2_cached_mask.json',
    'r68_source_preflight.json':'engine2_cached_preflight.json',
    'r68_executed_frozen_cells.json':'engine2_cached_cells.json',
    'eng/casmi_engine.py':'engine2_cached_casmi_engine.py','eng/pv.py':'engine2_cached_pv.py',
    'eng/pv_fp.py':'engine2_cached_pv_fp.py','eng/eng_runner.py':'engine2_cached_runner.py'}
SECOND='c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
PRIOR='33955e2fb32d3e8b6d030f5585f7823097194829f434df90f8214be44b7ba764'
ENGINE1_WEIGHTS={
    'fpnet_full1.pt':'d13a3611e499d7783c4a6fce5b04363eb297dcf70f2d7d00bb66f9ff1f547123',
    'ranker_v4b.pkl':'6172e926fb2de244f0b9189ed54e1ed8a15e76d166592b724129a4d6a34931da',
    'fe_A.pt':'edccf479a2a2e53461a06bc5e1aee4341b22abb32302c4f6d2c45281000d742a',
    'fe_B.pt':'6f60a22b3c3b21aa48d47328bb9523bdf07cc004bfb72966e0f9713507c24f2e',
    'fe_D.pt':'8ae5bee2c978f4f01ea7cfe29b514cd3e9112006ab51aa8b13f20e26e9365362'}

def check(ok,message):
    if not ok:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def utc():return datetime.now(timezone.utc).isoformat()
def inside(root,rel):
    p=(root/rel).resolve();check(p.is_relative_to(root.resolve()),'Path outside run folder');return p
@lru_cache(maxsize=100000)
def key(s):
    check(isinstance(s,str) and bool(s),'Missing SMILES')
    k=metric_key(s);check(k is not None,'Accepted unidentifiable structure');return k
@lru_cache(maxsize=100000)
def rawkey(s):return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]

class IdentityCheck:
    def __init__(self,mask,lookup_path):
        self.keys=set(mask['forbidden_metric_keys']);self.raw=set(mask['forbidden_raw_keys'])
        self.groups=set(mask['blocked_group_tokens']);self.hashes=set(mask['forbidden_smiles_sha256'])
        frame=pd.read_parquet(lookup_path,columns=['normalized_smiles','group_token','metric_key'])
        self.lookup={s:(g,k) for s,g,k in frame.itertuples(index=False,name=None)}
    @lru_cache(maxsize=100000)
    def blocked(self,s):
        known=self.lookup.get(s)
        return bool(key(s) in self.keys or rawkey(s) in self.raw or
                    hashlib.sha256(s.encode()).hexdigest() in self.hashes or
                    (known is not None and (known[0] in self.groups or known[1] in self.keys)))

def frozen_run(root,freeze_hash,arm):
    p=inside(root,'r68_complete.json');check(sha(p)==freeze_hash,'Root freeze hash differs')
    complete=read(p)
    check(complete.get('status')=='COMPLETE_FULL0480_MASKED_ARM','Incomplete full arm')
    check(complete.get('scope')==SCOPE and complete.get('arm')==arm,'Wrong arm/scope')
    check(complete.get('queries')==20 and complete.get('source_sha256')==SOURCE,'Wrong dimensions/source')
    check(all(complete.get(k) is False for k in ('labels_loaded','training','submission')),'Runtime not label-free')
    check(complete.get('engine2_execution_mode')=='REUSED_SEALED_V2' and complete.get('engine2_cache_sha256')==ENGINE2_CACHE and complete.get('engine2_computation_executed_this_run') is False,'Engine2 reuse not explicitly committed')
    files=complete.get('files');check(isinstance(files,dict),'Missing committed file map')
    required={'r68_predictions.jsonl','r68_runtime_audit.json','r68_engine1_trace.jsonl','r68_main_mask.json',
              'r68_engine2_mask.json','r68_pubchem_source_patch.json','r68_backfill_source_patch.json',
              'r68_frozen_recovery_check.json','r68_legacy_integrity.json','submission.csv',
              'neural_candidate_features.parquet','frozen_candidate_evidence.parquet',
              'outsider_evidence.parquet','v43_execution_receipt.json','candidate_audit.csv',
              'r68_executed_sources.json','r68_executed_frozen_cells.json','r68_source_preflight.json',
              'r68_engine2_reuse.json','eng_lists.json'}
    check(required<=set(files),'Missing required committed outputs: '+str(sorted(required-set(files))))
    for name,value in files.items():
        expected=value['sha256'] if isinstance(value,dict) else value
        check(sha(inside(root,name))==expected,'Changed committed output: '+name)
    return complete

def launch_revision(path,expected_sha,manifest):
    """Bind an explicitly approved technical revision, never a hardcoded v1 BUILD."""
    check(sha(path)==expected_sha,'Approved technical launch manifest differs')
    launch=read(path);files=launch.get('files',{})
    check(launch.get('source_sha256')==SOURCE and launch.get('second_model_sha256')==SECOND and launch.get('prior_full_sha256')==PRIOR,'Technical revision changed scientific source/weights/prior')
    check(launch.get('n_queries')==20 and launch.get('n_spectra')==75 and tuple(launch.get('arms',[]))==ARMS,'Technical revision changed design')
    check(launch.get('labels_for_scoring_uploaded') is False and launch.get('submission') is False and launch.get('source_weights_unchanged') is True,'Technical revision changed scientific contract')
    expected={'public_0480.ipynb':SOURCE,'generation_patch.py':GENERATION_PATCH,
              'queries.parquet':manifest['query_sha256'],'sample.csv':manifest['sample_sha256'],
              'reference_mask.json':manifest['mask_payload']['reference_mask_sha256'],
              'reference_identity_lookup.parquet':manifest['mask_payload']['lookup_sha256'],
              'final_model.pt':SECOND}
    check(all(files.get(k)==v for k,v in expected.items()),'Technical revision changed scientific artifacts')
    check(files.get('engine2_cache_freeze.json')==ENGINE2_FREEZE and files.get('engine2_cached_lists.json')==ENGINE2_CACHE and 'engine2_resume.py' in files,'Unapproved Engine2 cache/loader')
    for name,digest in files.items():
        # Bind reviewed local package source without reading candidate outputs.
        if name.endswith('.py') or name in ('PROTOCOL.txt','public_0480.ipynb'):
            check(sha(inside(path.parent,name))==digest,'Reviewed technical source changed: '+name)
    launch['_curator_payload_dir']=str(path.parent)
    return launch

def audit_executed_revision(root,runtime,arm,launch,launch_sha):
    executed=read(root/'r68_executed_sources.json')
    expected={k:v for k,v in launch['files'].items() if k.endswith('.py')}
    check(executed.get('arm')==arm and executed.get('payload_manifest_sha256')==launch_sha,'Executed arm/revision differs')
    check(executed.get('payload_source_sha256')==expected,'Executed adapter source differs from approved revision')
    check(runtime.get('payload_manifest_sha256')==launch_sha and runtime.get('runtime_source_sha256')==expected,'Runtime source bindings differ')
    check(executed.get('frozen_runner_adaptations')==runtime['full_integrity'].get('source_adaptations'),'Runner adaptation receipt differs')
    frozen_path=ROOT/'experiments/r67b_generation_repairs/upload/frozen.ipynb'
    check(sha(frozen_path)==FROZEN,'Scientific frozen notebook changed')
    frozen=read(frozen_path)['cells'];receipts=read(root/'r68_executed_frozen_cells.json')
    check(isinstance(receipts,list) and receipts,'Missing actual frozen-cell execution receipts')
    ids=[x.get('cell') for x in receipts]
    check(len(ids)==len(set(ids)) and {26,32,34,36,37,39,48}<=set(ids),'Missing/duplicate critical frozen stages')
    for row in receipts:
        i=row['cell'];check(isinstance(i,int) and 0<=i<len(frozen) and frozen[i]['cell_type']=='code','Unexpected frozen cell')
        original=hashlib.sha256(''.join(frozen[i]['source']).encode()).hexdigest()
        check(row.get('original_sha256')==original,'Frozen original scientific cell differs')
        digest=row.get('executed_sha256');check(isinstance(digest,str) and len(digest)==64,'Missing executed cell hash')
        if i not in (3,28,32,34,37,48):check(digest==original,'Unregistered frozen-cell modification')
    pre=read(root/'r68_source_preflight.json')
    check(pre.get('status')=='PASS_REAL_EMBEDDED_SOURCE_PREFLIGHT' and pre.get('source_sha256')==SOURCE and pre.get('frozen_sha256')==FROZEN,'Actual embedded-source preflight missing')
    actual={x['cell']:x for x in receipts}
    check(len(pre.get('cells',[]))==3 and {x['cell'] for x in pre['cells']}=={32,34,48},'Preflight source-stage coverage differs')
    check(all(actual.get(x['cell'])==x for x in pre['cells']),'Preflight differs from executed source')
    return {'launch_manifest_sha256':launch_sha,'source_files':len(expected),'frozen_cell_receipts':receipts}

def check_reuse_contract(reuse,expected,arm):
    """Pure metadata gate: inherited evidence must never masquerade as a new fit."""
    check(reuse.get('status')=='PASS_EXPLICIT_ENGINE2_REUSE' and reuse.get('arm')==arm,'Wrong reuse status/arm')
    check(reuse.get('computation_executed_this_run') is False and reuse.get('loader_executed_this_run') is True,'Cached computation claimed fresh')
    check(reuse.get('origin_arm')==ARMS[0] and reuse.get('origin_version')==2,'Wrong fixed cache origin')
    check(reuse.get('both_original_arms_byte_identical') is True and reuse.get('selection_by_outcome') is False and reuse.get('metadata_and_order_preserved') is True,'Cache selected or reconstructed')
    check(all(reuse.get(k)==v for k,v in expected.items()),'Cache provenance binding differs')
    check(reuse.get('actual_loader_sha256')!=reuse.get('cached_computation_cell32_sha256'),'Loader and computation identities conflated')
    check(reuse.get('remaining_forbidden')==0 and reuse.get('queries')==20,'Invalid reuse scope/mask')
    check(all(reuse.get(k) is False for k in ('labels_loaded','query_to_identity_mapping_loaded','training','gpu_used')),'Reuse loader loaded labels or performed inference/training')

def audit_engine2_reuse(root,complete,runtime,launch,launch_sha,manifest,qids,arm):
    payload=Path(launch['_curator_payload_dir']);fpath=payload/'engine2_cache_freeze.json'
    check(sha(fpath)==ENGINE2_FREEZE,'Cache freeze changed');freeze=read(fpath)
    check(freeze.get('status')=='PASS_SHARED_ENGINE2_CACHE_FREEZE' and freeze.get('source_sha256')==SOURCE,'Wrong cached computation source')
    check(freeze.get('selection_by_outcome') is False and freeze.get('labels_loaded') is False,'Cache selected using outcomes')
    check(freeze.get('payload_manifest_sha256')==ENGINE2_COMPUTATION_MANIFEST and freeze.get('shared_cache_sha256')==ENGINE2_CACHE,'Wrong origin manifest/cache')
    comparisons=('bytes_equal','parsed_objects_equal','query_order_equal','metric_candidate_order_equal','source_bytes_equal')
    check(all(freeze.get('comparison',{}).get(k) is True for k in comparisons),'Original arms not independently identical')
    origin=freeze['arms'][ARMS[0]]
    check(origin.get('version')==2 and origin.get('engine1_not_started') is True and origin.get('engine2_status')=='PASS_ENGINE2_RETRIEVAL_MASK','Cache origin did not complete Engine2 independently')
    check(origin.get('source_cell32_sha256')==ENGINE2_COMPUTATION_CELL,'Cached computation source changed')
    for name,flat in ENGINE2_CACHED_FILES.items():
        expected=origin['files'][name]
        check(launch['files'].get(flat)==expected and sha(payload/flat)==expected,'Cached artifact provenance changed: '+flat)
    check(all(v['files']['eng_lists.json']==ENGINE2_CACHE for v in freeze['arms'].values()),'Original output caches differ')
    reuse=read(root/'r68_engine2_reuse.json');pre=read(root/'r68_source_preflight.json')
    pre_reuse=pre.get('engine2_reuse',{});cells={x['cell']:x for x in read(root/'r68_executed_frozen_cells.json')}
    expected=dict(cache_freeze_sha256=ENGINE2_FREEZE,cache_sha256=ENGINE2_CACHE,
        original_cell32_sha256=ENGINE2_ORIGINAL_CELL,cached_computation_cell32_sha256=ENGINE2_COMPUTATION_CELL,
        actual_loader_sha256=cells[32]['executed_sha256'],origin_notebook=origin['origin'],origin_version=2,
        current_payload_manifest_sha256=launch_sha,computation_payload_manifest_sha256=ENGINE2_COMPUTATION_MANIFEST,
        query_sha256=manifest['query_sha256'],sample_sha256=manifest['sample_sha256'],
        mask_sha256=manifest['mask_payload']['reference_mask_sha256'],lookup_sha256=manifest['mask_payload']['lookup_sha256'],
        source_sha256=SOURCE,copied_original_receipt_sha256=origin['files']['r68_engine2_mask.json'])
    check_reuse_contract(reuse,expected,arm)
    check(cells[32]['original_sha256']==ENGINE2_ORIGINAL_CELL,'Loader lost original source commitment')
    for name in ('query_sha256','sample_sha256','mask_sha256','lookup_sha256','source_sha256'):check(freeze.get(name)==expected[name],'Cache scientific input changed: '+name)
    check(pre.get('engine2_execution_mode')=='REUSED_SEALED_V2' and pre_reuse.get('computation_executed_this_run') is False,'Source preflight misstates reuse')
    for name in ('cache_freeze_sha256','cache_sha256','original_cell32_sha256','cached_computation_cell32_sha256','actual_loader_sha256','computation_payload_manifest_sha256','origin_notebook','origin_version'):
        check(pre_reuse.get(name)==expected[name],'Preflight reuse binding differs')
    check(runtime.get('engine2_execution_mode')=='REUSED_SEALED_V2' and runtime.get('engine2_cache_sha256')==ENGINE2_CACHE,'Full runtime misstates inherited Engine2')
    check(runtime.get('original_public_ranker_refit_executed_this_run') is False,'Inherited public refit claimed fresh')
    check(runtime.get('engine2_reuse')==reuse,'Nested reuse receipt differs')
    check(sha(root/'r68_engine2_mask.json')==expected['copied_original_receipt_sha256'],'Inherited mask receipt changed')
    check(sha(root/'eng_lists.json')==ENGINE2_CACHE,'Replayed Engine2 lists changed')
    cached=read(root/'eng_lists.json');check(set(cached)==qids,'Reused Engine2 IDs differ')
    canonical=json.dumps(cached,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    check(hashlib.sha256(canonical).hexdigest()==freeze['canonical_cache_sha256'],'Replayed Engine2 values/order changed')
    check(sum(len(x['smiles']) for x in cached.values())==reuse.get('candidate_count')==origin['candidates_in_export'],'Reused candidate count differs')
    for original,flat in (('r68_source_preflight.json','engine2_cached_preflight.json'),('r68_executed_frozen_cells.json','engine2_cached_cells.json')):
        old=read(payload/flat)
        rows=old['cells'] if isinstance(old,dict) else old
        cell32=[x for x in rows if x['cell']==32]
        check(cell32==[dict(cell=32,original_sha256=ENGINE2_ORIGINAL_CELL,executed_sha256=ENGINE2_COMPUTATION_CELL)],'Original executed Engine2 computation provenance differs')
    return {'execution_mode':'REUSED_SEALED_V2','computation_executed_this_run':False,
            'cache_freeze_sha256':ENGINE2_FREEZE,'cache_sha256':ENGINE2_CACHE,
            'computation_payload_manifest_sha256':ENGINE2_COMPUTATION_MANIFEST,'origin_version':2,
            'actual_loader_sha256':expected['actual_loader_sha256'],'candidate_count':reuse['candidate_count']}

def counters(v,fields=('rows_before','rows_after','removed')):
    check(v.get('remaining_forbidden')==0,'Forbidden retrieval survived runtime')
    a,b,c=(v.get(k) for k in fields)
    check(all(isinstance(x,int) and not isinstance(x,bool) and x>=0 for x in (a,b,c)),'Invalid counters')
    check(a==b+c,'Counter sum mismatch');return a,b,c

def audit_runtime(root,complete,arm,qids,manifest,launch,launch_sha):
    r=read(root/'r68_runtime_audit.json');files=complete['files']
    check(r.get('status')=='PASS_FULL0480_MASKED_INTEGRATION' and r.get('scope')==SCOPE,'Wrong runtime scope')
    check(r.get('arm')==arm and r.get('n_queries')==20,'Runtime arm/count mismatch')
    expected={'source_sha256':SOURCE,'query_sha256':manifest['query_sha256'],'sample_sha256':manifest['sample_sha256'],
              'mask_sha256':manifest['mask_payload']['reference_mask_sha256'],
              'lookup_sha256':manifest['mask_payload']['lookup_sha256'],'prior_sha256':PRIOR}
    check(all(r.get(k)==v for k,v in expected.items()),'Runtime data/source/prior binding mismatch')
    check(r.get('answers_loaded') is False and r.get('submission') is False,'Runtime used answers/submission')
    check(r.get('prior_weights_unchanged') is True and r.get('weights_unchanged') is True,'Changed weights/prior')
    check(r.get('new_experimental_training') is False and r.get('original_public_ranker_refit_preserved') is True,'Changed public training/refit behavior')
    weights=r.get('engine1_weights');check(isinstance(weights,dict) and bool(weights),'Missing actual Engine1 weights')
    actual={Path(k).name:v for k,v in weights.get('models',{}).items()}
    check(actual==ENGINE1_WEIGHTS,'Engine1 weights differ from frozen R67B')
    check(r.get('metadata_exposure_retained') is True and r.get('unseen_class3_generalization_claimed') is False,'Wrong exposure claim')
    full=r.get('full_integrity',{});check(full==read(root/'r68_legacy_integrity.json'),'Legacy integrity differs')
    check(full.get('status')=='PASS_TECHNICAL_ONLY' and not full.get('faults'),'Full runtime failed')
    check(full.get('source_sha256')==SOURCE and full.get('queries')==20,'Full source/count differs')
    check(full.get('public_model_pins_verified') is True and full.get('two_scorers_applied') is True,'Incomplete models')
    check(full.get('second_scorer_sha256')==SECOND,'Second scorer fallback')
    verified={Path(k).name:v for k,v in full.get('verified_engine1_weights',{}).items()}
    check(verified==ENGINE1_WEIGHTS,'Actual loaded Engine1 weights unverified')
    physical=full.get('physical',{});merge=full.get('merge',{})
    check(physical and not physical.get('error') and not physical.get('time_budget_exceeded') and 'skipped' not in str(physical.get('status','')).lower(),'Fragment check incomplete')
    check(merge.get('status')=='applied' and merge.get('output_sha256')==sha(root/'submission.csv'),'Final merge mismatch')
    coverage=full.get('simulator_coverage',{})
    check({'ice','gl'}<=set(coverage),'Simulator receipts missing')
    receipt=read(root/'v43_execution_receipt.json')
    check(receipt.get('placeholder_rows',0)==0 and receipt.get('main_errors',0)==0,'Fallback placeholder/error')
    check(receipt.get('input_molecules')==receipt.get('processed_molecules')==20,'Incomplete actual query execution')
    check(set(receipt.get('processed_ids',[]))==qids,'Executed query IDs differ')
    check({'ice','gl'}<=set(receipt.get('stages',{})),'Actual simulator stage receipts missing')
    allowed_diagnostics=('smiles rejected (inchi round trip):','smiles rejected (element outside VALID_ATOM_NUM):','smiles rejected (elements ')
    for stage,v in receipt.get('stages',{}).items():
        check(v.get('status')=='ok' and not v.get('error') and not v.get('n_pred_fail',0) and not v.get('n_feat_fail',0) and v.get('returncode',0) in (0,None),'Failed full stage '+stage)
        check(all(str(x).startswith(allowed_diagnostics) for x in v.get('errors',[])),'Unexpected stage diagnostic '+stage)
    ch=r['channels'];main=read(root/'r68_main_mask.json')
    check(main.get('status')=='PASS_ENGINE1_ONLY' and main.get('query_mapping_loaded') is False,'Main mask invalid')
    check(main.get('mask_sha256')==expected['mask_sha256'] and main.get('lookup_sha256')==expected['lookup_sha256'],'Main mask binding')
    summary={}
    for name in ('main_library','external_library'):
        check(ch[name]==main[name] and ch[name].get('status')=='PASS','Reference receipt differs')
        before,after,removed=counters(ch[name]);check(before>after>0,'No reference withdrawal')
        summary[name]={'before':before,'after':after,'removed':removed}
    loaded=main.get('loaded_library',{});check(loaded.get('rows_after',0)>0 and loaded.get('remaining_forbidden')==0,'Loaded main references unverified')
    for name,field in (('main_pool','candidate_checks'),('analog_seeds','checks')):
        v=ch[name];check(v==main[name] and v.get('status')=='PASS' and v.get('remaining_forbidden')==0,'Pool/seed mask invalid')
        checks=v.get(field,[]);pairs=[(x.get('query_id'),x.get('arm')) for x in checks]
        check(len(pairs)==20 and set(pairs)=={(q,arm) for q in qids},'Incomplete per-query mask checks')
        check(all(x.get('remaining_forbidden')==0 for x in checks),'Invalid per-query mask receipt')
    windows=ch['main_pool'].get('windows',[]);check(windows,'No main-pool windows audited')
    summary['main_pool']={'consulted_windows':len(windows),'sum_removed_rows_across_windows':sum(counters(x)[2] for x in windows),'globally_materialized_filtered_pool':False}
    e=ch['engine2'];inherited=read(root/'r68_engine2_mask.json')
    additions={'execution_mode','computation_executed_this_run','reuse_receipt'}
    check(set(e)==set(inherited)|additions and {k:e[k] for k in inherited}==inherited,'Inherited Engine2 receipt differs')
    check(e.get('execution_mode')=='REUSED_SEALED_V2' and e.get('computation_executed_this_run') is False and e.get('reuse_receipt')==r.get('engine2_reuse'),'Engine2 channel misstates inherited computation')
    check(e.get('status')=='PASS_ENGINE2_RETRIEVAL_MASK' and e.get('labels_loaded') is False,'Engine2 incomplete')
    check(e.get('mask_sha256')==expected['mask_sha256'] and e.get('lookup_sha256')==expected['lookup_sha256'],'Engine2 binding differs')
    check(e.get('pool_reindexed') is False and e.get('pool_arrays_modified') is False,'Engine2 index alignment changed')
    ecounts=counters(e['library']);check(e['library'].get('withdrawn_groups_found')==12,'Incomplete Engine2 reference closure')
    for x in e.get('windows',[]):counters(x,('before','after','removed'))
    for field in ('index_checks','channel_checks','record_checks','submission_checks'):
        values=e.get(field,[]);check(values and all(v.get('remaining_forbidden')==0 for v in values),'Missing Engine2 audit '+field)
    check(len(e['record_checks'])==20 and {x['query_id'] for x in e['record_checks']}==qids,'Engine2 query coverage differs')
    for x in e['record_checks']:
        check(x.get('neutral_mass_valid') is True and isinstance(x.get('target_mass'),(float,int)) and math.isfinite(x['target_mass']) and x['target_mass']>0,'Engine2 invalid neutral mass')
        check(isinstance(x.get('candidates'),int) and not isinstance(x['candidates'],bool) and x['candidates']>=0,'Engine2 invalid candidate count')
    nonempty={x['query_id'] for x in e['record_checks'] if x['candidates']>0}
    summary['engine2']={'library_before':ecounts[0],'library_after':ecounts[1],'removed':ecounts[2],'windows':len(e['windows']),
                        'queries_with_candidates':len(nonempty),'audited_empty_queries':len(qids-nonempty)}
    pc=ch['pubchem'];check(pc.get('status')=='PASS' and pc.get('remaining_forbidden')==0,'PubChem incomplete')
    pcfiles=sorted(k for k in files if k.startswith('r68_pubchem_mask_') and k.endswith('.jsonl'))
    all_pc=[x for f in pcfiles for x in lines(root/f)]
    check(pcfiles and all_pc==pc.get('records'),'PubChem raw receipts differ')
    for x in all_pc:
        counters(x);check(x.get('mask_sha256')==expected['mask_sha256'] and x.get('lookup_sha256')==expected['lookup_sha256'] and x.get('query_mapping_loaded') is False,'PubChem binding/query mapping invalid')
    stages={x['stage'] for x in all_pc}
    check('pubchem_before_pass1' in stages and 'pubchem_best_pool_fz_before_max' in stages,'PubChem preselection mask missing')
    check(sum(x['stage']=='pubchem_before_pass1' for x in all_pc)==20,'PubChem union-window coverage incomplete')
    check(sum(x['stage']=='pubchem_best_pool_fz_before_max' and float(x.get('ppm',0))==10. for x in all_pc)==20,'PubChem primary mass-window coverage incomplete')
    pcpatch=read(root/'r68_pubchem_source_patch.json')
    check(pcpatch.get('before_pubchem_pass1') is True and set(pcpatch.get('covers_stores',[]))=={'tier','delta_pc','growth_pc'} and pcpatch.get('pool_max_masked_before_selection') is True and pcpatch.get('generated_proposals_filtered') is False,'PubChem source-mask coverage incomplete')
    back=read(root/'r68_backfill_source_patch.json');check(back.get('stage')=='dreams_mass_fill_before_selection' and back.get('base_and_generated_lists_untouched') is True,'DreaMS hook not installed')
    dreams=ch['dreams'];dreamrows=[x for x in all_pc if x['stage']=='dreams_mass_fill_before_selection']
    check(dreams.get('records')==dreamrows and dreams.get('remaining_forbidden')==0,'DreaMS receipt differs')
    ca=pd.read_csv(root/'candidate_audit.csv');added=int(ca.dreams_added.sum())
    check(dreams.get('added')==added,'DreaMS additions mismatch')
    check((dreamrows and dreams.get('status')=='PASS') or (not dreamrows and added==0 and dreams.get('status')=='ORIGINAL_GATE_NOT_INVOKED'),'Unattested DreaMS fallback')
    outsider=ch['outsiders'];check(outsider.get('status')=='PASS' and outsider.get('remaining_forbidden_retrieved')==0,'Outsider recovery unverified')
    recovery=read(root/'r68_frozen_recovery_check.json')
    check(set(recovery)=={'engine2','pubchem','engine2_coverage'} and all(recovery[x].get('remaining_forbidden')==0 for x in ('engine2','pubchem')),'Exported recovery audit failed')
    ec=recovery['engine2_coverage']
    check(ec.get('status')=='PASS_ENGINE2_QUERY_COVERAGE' and ec.get('queries')==20 and ec.get('queries_with_candidates')==len(nonempty),'Engine2 audited coverage differs')
    check(set(ec.get('audited_empty_queries',[]))==qids-nonempty and ec.get('predictions_modified') is False and ec.get('missing_or_failed_queries_accepted') is False,'Unaudited Engine2 absence accepted')
    check(recovery['engine2'].get('exported_recovered')==len(nonempty) and recovery['pubchem'].get('exported_recovered')==20,'Exported channel counts differ')
    summary['pubchem']={'records':len(all_pc),'stages':sorted(stages)}
    summary['dreams']={'receipt_count':len(dreamrows),'added':added,'status':dreams['status']}
    summary['simulator_coverage']=coverage
    summary['technical_revision']=audit_executed_revision(root,r,arm,launch,launch_sha)
    summary['engine2_reuse']=audit_engine2_reuse(root,complete,r,launch,launch_sha,manifest,qids,arm)
    return r,summary

def audit_predictions(root,complete,arm,qids,guard):
    rows=lines(root/'r68_predictions.jsonl');traces=lines(root/'r68_engine1_trace.jsonl')
    check(len(rows)==len(traces)==20,'Wrong actual prediction/trace count')
    td={r['query_id']:r for r in traces};check(set(td)==qids,'Trace coverage differs')
    submission=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    check(list(submission.columns)==['molecule_id','smiles'] and submission.molecule_id.is_unique and set(submission.molecule_id)==qids,'Wrong final CSV format/IDs')
    final=dict(submission.itertuples(index=False,name=None));indexed={};count=Counter()
    for r in rows:
        q=r.get('query_id');check(q in qids and q not in indexed and r.get('arm')==arm,'Wrong prediction query/arm')
        t=td[q];check(t.get('arm')==arm,'Trace arm differs')
        mass=t.get('target_mass');check(isinstance(mass,(int,float)) and math.isfinite(mass) and mass>0,'Invalid target mass')
        check(r['recovered_candidates']==t['recovered_candidates'] and r['generation_audit']==t['generation_audit'],'Prediction trace differs')
        ga=r['generation_audit'];check(ga.get('query_id')==q and ga.get('mode')==arm and ga.get('audit_complete') is True and not ga.get('observer_errors') and not ga.get('generation_exception'),'Incomplete generator observation')
        rec=r['recovered_candidates'];gen=r['generated_proposals'];parents=ga.get('parents');products=ga.get('products')
        check(isinstance(parents,list) and isinstance(products,list),'Missing generation lineage')
        if ga.get('skipped'):check(not gen and bool(ga.get('skip_reason')),'Inconsistent generation skip')
        recovered=set()
        for v in rec:
            check(isinstance(v.get('pid'),int) and v['pid']>=0 and not guard.blocked(v['smiles']),'Masked recovered candidate')
            recovered.add(key(v['smiles']))
        admitted=set()
        for p in parents:
            check(isinstance(p.get('sid'),int) and not guard.blocked(p['parent_smiles']),'Masked/invalid analog parent')
            admitted.add((p['sid'],key(p['parent_smiles'])))
        accepted=set();produced=set();lineage=set()
        for p in products:
            s=p.get('standardized') or p.get('raw');k=metric_key(s) if isinstance(s,str) and s else None
            if k:produced.add(k)
            if p.get('status')!='accepted':continue
            check(k is not None,'Invalid accepted product')
            par=(p.get('parent_sid'),key(p.get('parent_smiles')));combo=p.get('combo')
            check(par in admitted and isinstance(combo,list) and 1<=len(combo)<=2,'Untraced generated product')
            allowed=('original_path',) if arm==ARMS[0] else ('original_path','corrected_carboxyl_CH3_mass')
            check(p.get('origin') in allowed,'Unregistered generation intervention')
            accepted.add(k);lineage.add((k,par,tuple(combo)))
        generated=set();metadata={};stage_ranks={}
        check(len(gen)==len(t['generated_proposals']),'Generation export count changed')
        for v,original in zip(gen,t['generated_proposals']):
            check(all(v.get(k)==value for k,value in original.items()),'Generation export altered original lineage')
            k=key(v['smiles']);check(v.get('pid',0)<0 and v.get('metric_key')==k,'Generated PID/key invalid')
            check((k,(v.get('parent_sid'),key(v.get('parent_smiles'))),tuple(v.get('combo',[]))) in lineage,'Generated candidate lacks exact admitted lineage')
            generated.add(k);known=v.get('known_documentation_prior_entry');check(isinstance(known,bool),'Missing documentary exposure audit')
            metadata[k]=metadata.get(k,False) or known
            sr=v.get('rank_by_stage');check(isinstance(sr,dict),'Missing stage survival audit')
            for name,rank in sr.items():
                check(name in complete['files'],'Stage ranking file not committed: '+name)
                check(isinstance(rank,int) and rank>=0,'Invalid stage rank')
            stage_ranks[k]=sr
        ranking=r.get('final_top25');check(isinstance(ranking,list) and 1<=len(ranking)<=25,'Invalid final list size')
        keys=[]
        for pos,v in enumerate(ranking,1):
            k=key(v['smiles']);check(v.get('key')==k and v.get('rank')==pos,'Wrong final metric identity/rank')
            check(not guard.blocked(v['smiles']) or k in generated,'Masked final candidate lacks same-query generation')
            check(v.get('generated_in_engine1')==(k in generated),'Incorrect final generated flag')
            keys.append(k)
        check(len(keys)==len(set(keys)),'Duplicate metric identities in full Top25')
        check([v['smiles'] for v in ranking]==final[q].split(';'),'Final export differs from actual submission order')
        indexed[q]={'mass':mass,'recovered':recovered,'generated':generated,'accepted':accepted,'produced':produced,
                    'rank25':keys,'metadata':metadata,'stage_ranks':stage_ranks,'n_generated':len(gen)}
        count.update(recovered_rows_checked=len(rec),generated_lineages_checked=len(gen),parents_checked=len(parents),final_rows_checked=len(keys))
    check(set(indexed)==qids,'Incomplete final query coverage')
    # Check stage-rank claims against frozen CSVs, independently of runtime annotations.
    stage_files={name for v in indexed.values() for sr in v['stage_ranks'].values() for name in sr}
    for name in stage_files:
        df=pd.read_csv(root/name,dtype=str,keep_default_na=False)
        check(list(df.columns)==['molecule_id','smiles'] and df.molecule_id.is_unique and set(df.molecule_id)==qids,'Invalid stage export')
        ranks={q:[key(s) for s in text.split(';') if s] for q,text in df.itertuples(index=False,name=None)}
        for q,v in indexed.items():
            for k,sr in v['stage_ranks'].items():
                if name in sr:check(sr[name]==(ranks[q].index(k)+1 if k in ranks[q] else 0),'Stage survival rank mismatch')
    outside=pd.read_parquet(root/'outsider_evidence.parquet',columns=['molecule_id','smiles','source'])
    for q,s,source in outside.itertuples(index=False,name=None):
        check(str(q) in qids,'Outsider unknown query')
        if guard.blocked(s):check(source in ('main_tail','fusion_overflow') and key(s) in indexed[str(q)]['generated'],'Masked outsider lacks same-query lineage')
    count['outsider_rows_checked']=len(outside)
    # Check inherited lists under the current exact mask, retaining Engine2's
    # original keys/order: three historic key differences are not rewritten.
    cached=read(root/'eng_lists.json');check(set(cached)==qids,'Inherited Engine2 query set differs')
    for values in cached.values():
        check(set(values)=={'smiles','keys'} and 1<=len(values['smiles'])==len(values['keys'])<=40,'Invalid inherited Engine2 list')
        for s,k in zip(values['smiles'],values['keys']):
            check(not guard.blocked(s),'Inherited Engine2 candidate violates current mask')
            count['inherited_engine2_metric_key_differences']+=int(key(s)!=k)
            count['inherited_engine2_candidates_checked']+=1
    return indexed,dict(count)

def rr(rank):return Fraction(1,rank) if rank else Fraction(0)
def evaluate(indexed,answers):
    private=[]
    for x in answers['cases']:
        q=x['case_id'];truth=x['key'];check(key(x['smiles'])==truth,'Truth metric changed')
        group='withdrawn' if x['structure_withdrawn'] else 'intact_control'
        for arm in ARMS:
            v=indexed[arm][q];rank=v['rank25'].index(truth)+1 if truth in v['rank25'] else 0
            if group=='withdrawn':check(truth not in v['recovered'],'Withdrawn truth retrieved')
            private.append({'query_id':q,'arm':arm,'group':group,'rank25':rank,'mrr25':float(rr(rank)),
                'top1':int(rank==1),'top3':int(0<rank<=3),'top25':int(rank>0),
                'generated_target':int(truth in v['generated']),'accepted_target':int(truth in v['accepted']),
                'returned_product_target':int(truth in v['produced']),'recovered_target':int(truth in v['recovered']),
                'generated_target_has_prior_metadata':int(v['metadata'].get(truth,False)),
                'generated_target_stage_ranks':v['stage_ranks'].get(truth,{}),'n_generated':v['n_generated']})
    aggregate={};paired={};count_fields=('top1','top3','top25','generated_target','accepted_target','returned_product_target','recovered_target','generated_target_has_prior_metadata')
    for group in ('withdrawn','intact_control','all_designed20'):
        subset=[x for x in private if group=='all_designed20' or x['group']==group]
        b={x['query_id']:x for x in subset if x['arm']==ARMS[0]};m={x['query_id']:x for x in subset if x['arm']==ARMS[1]}
        aggregate[group]={}
        for arm in ARMS:
            rows=[x for x in subset if x['arm']==arm];n=len(rows)
            aggregate[group][arm]={'n':n,'counts':{f:sum(x[f] for x in rows) for f in count_fields},
                'mrr25':float(sum((rr(x['rank25']) for x in rows),Fraction(0))/n),'generated_proposals':sum(x['n_generated'] for x in rows)}
        deltas=[rr(m[q]['rank25'])-rr(b[q]['rank25']) for q in b];mean=sum(deltas,Fraction(0))/len(b)
        paired[group]={'delta_mrr25':float(mean),'delta_mrr25_exact':str(mean),
            'improved_rr':sum(d>0 for d in deltas),'damaged_rr':sum(d<0 for d in deltas),'unchanged_rr':sum(d==0 for d in deltas),
            'paired_counts':{f:{'new_successes':sum(m[q][f]>b[q][f] for q in b),'lost_successes':sum(m[q][f]<b[q][f] for q in b)} for f in ('top1','top3','top25','generated_target')}}
    positive=Fraction(paired['all_designed20']['delta_mrr25_exact'])>0
    safe=paired['intact_control']['damaged_rr']==0
    return private,aggregate,paired,{'passed':bool(positive and safe),'overall_mean_rr_strictly_positive':positive,'zero_individual_control_rr_damage':safe,'no_significance_claim':True,'authorizes_only_fresh_confirmation_design':bool(positive and safe)}

def r67_diagnostic(private):
    # Same curator's already-evaluated development pilot; only read AFTER R68 label gate.
    prior=ROOT/'experiments/r67b_generation_repairs/evaluation_v1'
    check(sha(prior/'RESULTS.json')=='35898e5884664a6eab7bea3ff691cc9651b8bf8423000fa623b9e04db01b236c','R67 result commitment changed')
    check(sha(prior/'per_query_private.json')=='d5ebf28ce95cb6252adaf348b5abec23d20b7c30a161b759127ad0a9334e8466','R67 private diagnostic commitment changed')
    old=read(prior/'per_query_private.json');by={(x['query_id'],x['arm']):x for x in old}
    new_ids=[q for q,a in by if a==ARMS[0] and by[(q,ARMS[1])]['generated_target']>by[(q,ARMS[0])]['generated_target']]
    check(len(new_ids)==1,'R67 preidentified diagnostic count changed')
    result={'preidentified_case_count':len(new_ids),'identity_revealed':False,'used_as_additional_gate':False,'arms':{}}
    for arm in ARMS:
        rows=[x for x in private if x['query_id'] in new_ids and x['arm']==arm]
        result['arms'][arm]={'generated_target':sum(x['generated_target'] for x in rows),'top1':sum(x['top1'] for x in rows),'top25':sum(x['top25'] for x in rows),'mrr25':sum(x['mrr25'] for x in rows)/len(rows),
                             'has_existing_prior_metadata':sum(x['generated_target_has_prior_metadata'] for x in rows)}
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline-dir',type=Path,required=True);ap.add_argument('--mass-dir',type=Path,required=True)
    ap.add_argument('--baseline-freeze',required=True);ap.add_argument('--mass-freeze',required=True)
    ap.add_argument('--launch-manifest',type=Path,required=True)
    ap.add_argument('--launch-manifest-sha256',required=True)
    ap.add_argument('--panel',type=Path,default=ROOT/'experiments/r67b_generation_repairs/panel')
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--ack-after-root-freeze-notice',action='store_true')
    args=ap.parse_args();check(args.ack_after_root_freeze_notice,'No explicit two-arm root freeze notice')
    check(rdBase.rdkitVersion=='2026.03.3','Wrong RDKit metric version');check(not args.out.exists(),'Refuse evaluation overwrite')
    check(args.baseline_dir.resolve()!=args.mass_dir.resolve(),'Arms must be isolated')
    panel=args.panel.resolve();manifest=read(panel/'safe_manifest.json')
    launch=launch_revision(args.launch_manifest.resolve(),args.launch_manifest_sha256,manifest)
    for filename,field in (('queries.parquet','query_sha256'),('sample.csv','sample_sha256')):check(sha(panel/filename)==manifest[field],'Panel changed')
    mp=manifest['mask_payload'];maskpath=inside(panel,mp['reference_mask_relative_path']);lookup=inside(panel,mp['lookup_relative_path'])
    check(sha(maskpath)==mp['reference_mask_sha256'] and sha(lookup)==mp['lookup_sha256'],'Mask/alias lookup changed')
    guard=IdentityCheck(read(maskpath),lookup)
    sample=pd.read_csv(panel/'sample.csv',dtype=str,keep_default_na=False);qids=set(sample.molecule_id)
    check(len(qids)==len(sample)==20,'Wrong frozen panel')
    indexed={};runtime={};summaries={};audits={};freezes=dict(zip(ARMS,(args.baseline_freeze,args.mass_freeze)))
    for arm,folder in zip(ARMS,(args.baseline_dir,args.mass_dir)):
        folder=folder.resolve();complete=frozen_run(folder,freezes[arm],arm)
        runtime[arm],summaries[arm]=audit_runtime(folder,complete,arm,qids,manifest,launch,args.launch_manifest_sha256)
        indexed[arm],audits[arm]=audit_predictions(folder,complete,arm,qids,guard)
    for field in ('source_sha256','query_sha256','sample_sha256','mask_sha256','lookup_sha256','prior_sha256','engine1_weights','payload_manifest_sha256','runtime_source_sha256'):
        check(runtime[ARMS[0]][field]==runtime[ARMS[1]][field],'Arms differ in '+field)
    check(summaries[ARMS[0]]['technical_revision']==summaries[ARMS[1]]['technical_revision'],'Arms executed different frozen cells/technical revisions')
    check(summaries[ARMS[0]]['engine2_reuse']==summaries[ARMS[1]]['engine2_reuse'],'Arms did not consume the same inherited Engine2 computation')
    for q in qids:
        b,m=(indexed[a][q] for a in ARMS)
        check(abs(b['mass']-m['mass'])<=1e-8 and b['recovered']==m['recovered'],'Query or Engine1 recovery differs between arms')
    args.out.mkdir(parents=True)
    gate={'utc':utc(),'status':'PASS_BEFORE_LABEL_JOIN','freeze_sha256':freezes,
          'evaluator_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'curator_protocol.txt'),
          'panel_manifest_sha256':sha(panel/'safe_manifest.json'),'launch_manifest_sha256':args.launch_manifest_sha256,
          'runtime_receipts':summaries,'independent_checks':audits,
          'reference_checks_are_runtime_attestations':True,'answer_file_opened':False,'other_reserves_read':False}
    save(args.out/'LABEL_JOIN_GATE.json',gate)
    answerpath=panel/'curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json'
    check(sha(answerpath)==manifest['private_answers_commitment_sha256'],'Answer commitment differs')
    answers=read(answerpath);check(len(answers['cases'])==20 and {x['case_id'] for x in answers['cases']}==qids and sum(x['structure_withdrawn'] for x in answers['cases'])==12,'Answer alignment differs')
    private,aggregate,paired,scientific_gate=evaluate(indexed,answers)
    save(args.out/'per_query_private.json',private)
    diagnostic=r67_diagnostic(private)
    result={'utc':utc(),'status':'COMPLETE_FROZEN_FULL0480_DEVELOPMENT_EVALUATION','freeze_sha256':freezes,
            'label_join_gate_sha256':sha(args.out/'LABEL_JOIN_GATE.json'),'group_aggregates':aggregate,'paired_vs_original':paired,
            'preinscribed_gate':scientific_gate,'r67_preidentified_gain_survival':diagnostic,
            'limits':['Same20 development panel as R67B; no independent confirmation or significance claim.',
                'All20 NP identities exposed to public training and MSG; retrieval withdrawal does not erase weights.',
                'Documentary metadata and priors retained unchanged and may describe generated targets.',
                'Engine2 output and mask receipts are inherited from sealed v2, shared byte-for-byte; no fresh Engine2 fit/inference is claimed.',
                'Full-library exclusion uses frozen runtime attestations; exported candidates and seeds independently checked.',
                'MRR describes the designed12/8 mixture, not a Kaggle leaderboard score.'],
            'engine2_execution_mode':'REUSED_SEALED_V2','engine2_recomputed':False,
            'engine2_cache_sha256':ENGINE2_CACHE,
            'other_reserves_read':False,'submission':False,'new_training':False}
    save(args.out/'RESULTS.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
