"""Engine1 mechanism evaluation; run ONLY after explicit root freeze notice."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,math,sys
from pathlib import Path
from datetime import datetime,timezone
from functools import lru_cache
from collections import Counter
import pandas as pd
import pyarrow as pa
from rdkit import Chem,rdBase
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
ARMS=('baseline_observer','mass_delta_only','reverse_order_only')

def check(condition,message):
    if not condition:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def utc():return datetime.now(timezone.utc).isoformat()
def file_in(root,rel):
    p=(root/rel).resolve();check(p.is_relative_to(root.resolve()),'Output path escapes run directory');return p
@lru_cache(maxsize=100000)
def key(s):
    check(isinstance(s,str) and bool(s),'Missing SMILES')
    k=metric_key(s);check(k is not None,'Unidentifiable accepted candidate');return k
@lru_cache(maxsize=100000)
def rawkey(s):return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]

def audit_runtime(runtime,mask_sha,lookup_sha,qids):
    check(runtime.get('status')=='PASS_ENGINE1_ONLY' and runtime.get('scope')=='ENGINE1_ONLY','Wrong runtime scope/status')
    check(runtime.get('mask_sha256')==mask_sha,'Runtime mask hash mismatch')
    check(runtime.get('lookup_sha256')==lookup_sha,'Runtime lookup hash mismatch')
    check(runtime.get('query_mapping_loaded') is False and runtime.get('all_full_baseline_channels_run') is False,'Runtime claims forbidden mapping/full scope')
    summaries={}
    def counts(v):
        check(v.get('remaining_forbidden')==0,'Forbidden identity survived runtime channel')
        before,after,removed=(v.get(x) for x in ('rows_before','rows_after','removed'))
        check(all(isinstance(x,int) and not isinstance(x,bool) and x>=0 for x in (before,after,removed)),'Invalid runtime counters')
        check(before==after+removed,'Runtime counters inconsistent')
        return before,after,removed
    for channel in ('main_library','external_library'):
        v=runtime.get(channel);check(isinstance(v,dict) and v.get('status')=='PASS','Reference cache audit missing')
        before,after,removed=counts(v);check(before>0 and after>0 and removed>0,'No actual cache exclusion')
        summaries[channel]={'before':before,'after':after,'removed':removed}
    loaded=runtime.get('loaded_library',{});check(loaded.get('remaining_forbidden')==0 and loaded.get('rows_after',0)>0,'Loaded library not audited')
    pool=runtime.get('main_pool',{});seeds=runtime.get('analog_seeds',{})
    check(pool.get('status')==seeds.get('status')=='PASS','Pool or seed audit missing')
    check(pool.get('remaining_forbidden')==seeds.get('remaining_forbidden')==0,'Pool/seed mask failed')
    windows=pool.get('windows');check(isinstance(windows,list) and len(windows)>=60,'Missing consulted windows')
    window_counts=[counts(v) for v in windows]
    expected={(q,a) for q in qids for a in ARMS}
    extras={}
    for name,checks in [('candidate_checks',pool.get('candidate_checks')),('seed_checks',seeds.get('checks'))]:
        check(isinstance(checks,list),'Missing per-query runtime checks')
        pairs=[]
        for v in checks:
            check(v.get('remaining_forbidden')==0,'Per-query forbidden identity')
            check(v.get('query_id') in qids and v.get('arm') in (*ARMS,'unobserved_parity'),'Unexpected runtime query/arm')
            pairs.append((v['query_id'],v['arm']))
        check(len(pairs)==len(set(pairs)),'Duplicate runtime query/arm checks')
        check(expected<=set(pairs),'Missing one of60 runtime checks')
        extra=set(pairs)-expected;check(len(extra)==2 and all(a=='unobserved_parity' for q,a in extra),'Expected exactly2 parity checks')
        extras[name]=extra
    check(extras['candidate_checks']==extras['seed_checks'],'Parity checks differ')
    summaries['main_pool']={'consulted_windows':len(windows),'sum_removed_rows_across_windows':sum(x[2] for x in window_counts),
        'full_catalogue_globally_filtered':False,'per_arm_candidate_checks':60}
    summaries['analog_seeds']={'per_arm_checks':60,'parity_checks':2}
    return summaries

def audit_predictions(rows,qids,mask):
    forbidden=set(mask['forbidden_metric_keys']);raw=set(mask['forbidden_raw_keys']);smi_hash=set(mask['forbidden_smiles_sha256'])
    def blocked(s):return key(s) in forbidden or rawkey(s) in raw or hashlib.sha256(s.encode()).hexdigest() in smi_hash
    indexed={};audit=Counter()
    for r in rows:
        q,a=r.get('query_id'),r.get('arm');check(q in qids and a in ARMS,'Unknown query/arm')
        check((q,a) not in indexed,'Duplicate query/arm')
        check(r.get('scope')=='ENGINE1_COMPONENT_NOT_FULL0480','Wrong prediction scope')
        mass=r.get('target_mass');check(isinstance(mass,(int,float)) and math.isfinite(mass) and mass>0,'Invalid target mass')
        for field in ('recovered_candidates','generated_proposals','ranked_top60','final_top25'):
            check(isinstance(r.get(field),list),'Missing candidate export '+field)
        rec=r['recovered_candidates'];gen=r['generated_proposals'];rk=[];gk=[]
        for v in rec:
            check(isinstance(v.get('pid'),int) and v['pid']>=0,'Wrong recovery pid')
            check(not blocked(v['smiles']),'Masked recovered structure');rk.append(key(v['smiles']))
        for v in gen:
            check(isinstance(v.get('pid'),int) and v['pid']<0,'Wrong generated pid');gk.append(key(v['smiles']))
        ga=r.get('generation_audit');check(isinstance(ga,dict),'Missing generation audit, including skip object')
        check(ga.get('query_id')==q and ga.get('mode')==a,'Trace query/arm mismatch')
        check(ga.get('audit_complete') is True and not ga.get('observer_errors') and not ga.get('generation_exception'),'Incomplete generator trace')
        if ga.get('skipped'):check(not gen and bool(ga.get('skip_reason')),'Invalid skipped generator')
        parents=ga.get('parents');products=ga.get('products')
        check(isinstance(parents,list) and isinstance(products,list),'Missing trace parents/products')
        allowed_parents=set()
        for p in parents:
            check(isinstance(p.get('sid'),int) and bool(p.get('parent_smiles')),'Missing observed parent')
            check(not blocked(p['parent_smiles']),'Masked analog seed')
            allowed_parents.add((p['sid'],key(p['parent_smiles'])))
        accepted=set();produced=set();traced=set()
        for p in products:
            s=p.get('standardized') or p.get('raw');pk=metric_key(s) if isinstance(s,str) and s else None
            if pk:produced.add(pk)
            if p.get('status')!='accepted':continue
            check(pk is not None,'Invalid accepted product')
            parent=(p.get('parent_sid'),key(p.get('parent_smiles')))
            check(parent in allowed_parents,'Accepted product lacks admissible parent trace')
            combo=p.get('combo');check(isinstance(combo,list) and 1<=len(combo)<=2,'Unrecorded transform combo')
            check(p.get('origin') in ('original_path','corrected_carboxyl_CH3_mass','added_reverse_order'),'Unknown product origin')
            accepted.add(pk);traced.add((pk,parent,tuple(combo)))
        for v,k in zip(gen,gk):
            check((k,(v.get('parent_sid'),key(v.get('parent_smiles'))),tuple(v.get('combo',[]))) in traced,'Generated export lacks exact accepted lineage')
        k60=[key(v['smiles']) for v in r['ranked_top60']];k25=[key(v['smiles']) for v in r['final_top25']]
        check(len(k60)<=60 and len(k25)<=25,'Ranking cap exceeded')
        check(r['final_top25']==r['ranked_top60'][:25],'Engine1 Top25 not exact prefix of Top60')
        check(set(k60)<=set(rk)|set(gk),'Ranked structure missing from origins')
        audit['metric_alias_duplicate_top25_positions']+=len(k25)-len(set(k25))
        audit['recovered_rows_checked']+=len(rec);audit['generated_lineages_checked']+=len(gen);audit['parents_checked']+=len(parents)
        indexed[(q,a)]={'mass':mass,'recovered':set(rk),'generated':set(gk),'accepted_trace':accepted,'produced':produced,
            'rank25':k25,'n_generated':len(gen),'reaction_applications':int(ga.get('counts',{}).get('reaction_applications',0)),
            'generation_seconds':float(ga.get('seconds_including_observation',0))}
    check(set(indexed)=={(q,a) for q in qids for a in ARMS},'Incomplete20x3 predictions')
    for q in qids:
        b=indexed[(q,ARMS[0])]
        for a in ARMS[1:]:
            v=indexed[(q,a)];check(v['recovered']==b['recovered'],'Recovery pool changed between generator arms')
            check(abs(v['mass']-b['mass'])<=1e-8,'Query mass changed between arms')
    return indexed,dict(audit)

def evaluate(indexed,answers):
    rows=[]
    for x in answers['cases']:
        q=x['case_id'];truth=x['key'];group='withdrawn' if x['structure_withdrawn'] else 'intact_control'
        check(key(x['smiles'])==truth,'Answer metric identity changed')
        for arm in ARMS:
            v=indexed[(q,arm)];rank=v['rank25'].index(truth)+1 if truth in v['rank25'] else 0
            if group=='withdrawn':check(truth not in v['recovered'],'Withdrawn truth leaked through recovery')
            rows.append({'query_id':q,'arm':arm,'group':group,'returned_product_target':int(truth in v['produced']),
                'accepted_trace_target':int(truth in v['accepted_trace']),'generated_target':int(truth in v['generated']),
                'recovered_target':int(truth in v['recovered']),'top1':int(rank==1),'top25':int(rank>0),
                'rank25':rank,'mrr25':1/rank if rank else 0.,'n_generated':v['n_generated'],
                'reaction_applications':v['reaction_applications'],'generation_seconds':v['generation_seconds']})
    aggregate={};contrasts={}
    metrics=('returned_product_target','accepted_trace_target','generated_target','recovered_target','top1','top25')
    for group in ('withdrawn','intact_control','all_designed20'):
        subset=[r for r in rows if group=='all_designed20' or r['group']==group]
        aggregate[group]={};contrasts[group]={}
        base={r['query_id']:r for r in subset if r['arm']==ARMS[0]}
        for arm in ARMS:
            selected=[r for r in subset if r['arm']==arm];n=len(selected)
            counts={m:sum(r[m] for r in selected) for m in metrics}
            aggregate[group][arm]={'n':n,'counts':counts,'rates':{k:v/n for k,v in counts.items()},
                'mrr25':sum(r['mrr25'] for r in selected)/n,'generated_proposals':sum(r['n_generated'] for r in selected),
                'reaction_applications':sum(r['reaction_applications'] for r in selected),
                'generation_seconds_including_observation':sum(r['generation_seconds'] for r in selected)}
            if arm!=ARMS[0]:
                changes={m:{'new_successes':sum(r[m]>base[r['query_id']][m] for r in selected),
                    'lost_successes':sum(r[m]<base[r['query_id']][m] for r in selected)} for m in ('generated_target','top1','top25')}
                contrasts[group][arm]={'paired_counts':changes,'delta_mrr25':sum(r['mrr25']-base[r['query_id']]['mrr25'] for r in selected)/n}
    return rows,aggregate,contrasts

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--freeze',default='r67b_complete.json')
    ap.add_argument('--freeze-sha256',required=True)
    ap.add_argument('--predictions',default='r67b_predictions.jsonl')
    ap.add_argument('--runtime-audit',default='r67b_runtime_audit.json')
    ap.add_argument('--panel',type=Path,default=HERE/'panel')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ack-after-root-freeze-notice',action='store_true')
    args=ap.parse_args()
    check(args.ack_after_root_freeze_notice,'No explicit root freeze notice acknowledged')
    check(rdBase.rdkitVersion=='2026.03.3','Wrong metric RDKit version')
    check(not args.out.exists(),'Refuse overwrite of previous evaluation')
    freeze_path=file_in(args.run_dir,args.freeze)
    check(sha(freeze_path)==args.freeze_sha256,'Freeze commitment mismatch')
    freeze=read(freeze_path)
    check(freeze.get('status')=='COMPLETE_ENGINE1_TECHNICAL_ONLY','Run incomplete or wrong scope')
    check(freeze.get('scope')=='ENGINE1_COMPONENT_NOT_FULL0480','Wrong component scope')
    check(freeze.get('queries')==20 and freeze.get('prediction_rows')==60 and tuple(freeze.get('arms',[]))==ARMS,'Run dimensions differ')
    check(freeze.get('labels_loaded') is False and freeze.get('answers_evaluated') is False,'Responses already accessed by runtime')
    files=freeze.get('files');check(isinstance(files,dict),'Missing frozen hashes')
    for rel,value in files.items():
        expected=value['sha256'] if isinstance(value,dict) else value
        check(sha(file_in(args.run_dir,rel))==expected,'Committed output changed: '+rel)
    for rel in (args.predictions,args.runtime_audit,'r67b_parity.json','r67b_executed_sources.json'):
        check(rel in files,'Required output not frozen: '+rel)
    parity=read(file_in(args.run_dir,'r67b_parity.json'))
    check(len(parity)==2 and all(v.get('status')=='PASS_EXACT' and v.get('original_sha256')==v.get('observer_sha256') for v in parity),'Observer changed original Engine1 outputs')
    panel=args.panel.resolve();manifest=read(panel/'safe_manifest.json')
    check(sha(panel/'queries.parquet')==manifest['query_sha256'] and sha(panel/'sample.csv')==manifest['sample_sha256'],'Panel changed')
    maskpath=panel/manifest['mask_payload']['reference_mask_relative_path']
    lookuppath=panel/manifest['mask_payload']['lookup_relative_path']
    check(sha(maskpath)==manifest['mask_payload']['reference_mask_sha256'],'Mask changed')
    check(sha(lookuppath)==manifest['mask_payload']['lookup_sha256'],'Lookup changed')
    mask=read(maskpath)
    sample=pd.read_csv(panel/'sample.csv',dtype=str,keep_default_na=False);qids=set(sample.molecule_id)
    check(len(qids)==len(sample)==20,'Bad query panel')
    runtime=read(file_in(args.run_dir,args.runtime_audit))
    receipts=audit_runtime(runtime,sha(maskpath),sha(lookuppath),qids)
    rows=[json.loads(line) for line in file_in(args.run_dir,args.predictions).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    indexed,counters=audit_predictions(rows,qids,mask)
    check({v['query_id'] for v in parity}<=qids,'Parity IDs outside panel')
    args.out.mkdir(parents=True)
    gate={'utc':utc(),'status':'PASS_BEFORE_LABEL_JOIN','prediction_freeze_sha256':args.freeze_sha256,
        'evaluator_sha256':sha(Path(__file__)),'evaluation_protocol_sha256':sha(HERE/'EVALUATION_PROTOCOL.txt'),
        'panel_manifest_sha256':sha(panel/'safe_manifest.json'),'query_arm_rows':60,'runtime_receipts':receipts,
        'independently_checked_candidates_and_seeds':counters,'reference_checks_are_runtime_attestations':True,
        'whole_catalogue_global_mask_claimed':False,'answer_file_opened':False}
    save(args.out/'LABEL_JOIN_GATE.json',gate)
    answerpath=panel/'curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json'
    check(sha(answerpath)==manifest['private_answers_commitment_sha256'],'Answer commitment changed')
    answers=read(answerpath)
    check({x['case_id'] for x in answers['cases']}==qids and len(answers['cases'])==20,'Answer alignment differs')
    check(sum(x['structure_withdrawn'] for x in answers['cases'])==12,'Wrong hidden assignment')
    private_rows,aggregate,contrasts=evaluate(indexed,answers)
    save(args.out/'per_query_private.json',private_rows)
    result={'utc':utc(),'status':'COMPLETE_FROZEN_ENGINE1_MECHANISM_EVALUATION','engine1_only':True,
        'full0480_increment_tested':False,'group_aggregates':aggregate,'paired_vs_original':contrasts,
        'prediction_freeze_sha256':args.freeze_sha256,'label_join_gate_sha256':sha(args.out/'LABEL_JOIN_GATE.json'),
        'limits':['N12 withdrawn/N8 controls: descriptive mechanism pilot, not significance or population performance.',
            'All selected NP identities are exposed to public training and MSG.',
            'Top25 order is original Engine1; duplicate metric aliases retain their original rank positions.',
            'Returned-product coverage is after derive output truncation, before generator acceptance filters, not all reaction intermediates.',
            'No arm/parameter optimization or full .480 leaderboard claim from this panel.'],
        'other_reserves_read':False,'new_training':False,'submission':False}
    save(args.out/'RESULTS.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
