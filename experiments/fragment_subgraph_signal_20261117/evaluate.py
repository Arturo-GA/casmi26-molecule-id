"""Evaluate only the 301 observed identities after four prediction files freeze.

No fitting, feature construction, hyperparameter selection, or reserved panels.
Manifest paths are relative to this experiment, or absolute within the workspace.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,collections,csv,functools,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ARMS=('FULL','BAG','PERM','FULL_NO_SPECTRUM')
TOL=1e-7
CPU0=time.process_time()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(4<<20),b''):h.update(part)
    return h.hexdigest()

def save(path,value):
    p=Path(path);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)

def resolve(path):
    p=(HERE/path).resolve()
    if not p.is_relative_to(ROOT.resolve()):raise ValueError('Input outside workspace')
    return p

def rank_expectation(blocks,target):
    """Uniform tie order; a block crossing rank25 retains its full denominator."""
    start=1
    for block in blocks:
        if target in block:
            end=start+len(block)-1
            return {'mrr25':sum(1./r for r in range(start,min(end,25)+1))/len(block),
                    'top1':1./len(block) if start==1 else 0.,'rank_min':start,'rank_max':end}
        start+=len(block)
    return {'mrr25':0.,'top1':0.,'rank_min':0,'rank_max':0}

def ranking_blocks(rows,scores,valid):
    good=sorted((r for r in rows if valid[r['row']]),
                key=lambda r:(-float(scores[r['row']]),int(r['baseline_rank']),r['candidate_key']))
    bad=sorted((r for r in rows if not valid[r['row']]),
               key=lambda r:(int(r['baseline_rank']),r['candidate_key']))
    blocks=[];anchor=None
    for row in good:
        value=float(scores[row['row']])
        if anchor is None or anchor-value>TOL:
            blocks.append([]);anchor=value
        blocks[-1].append(row['candidate_key'])
    # Invalids are a ranked tail, never combined numerically with model logits.
    blocks.extend([[r['candidate_key']] for r in bad])
    return blocks

def verify_row_mapping(rows,pool_records,families,query_index,family_index):
    """Reconstruct the producer's ordering from its frozen pre-score inputs."""
    pool={r['id']:r for r in pool_records}
    assert len(pool)==len(pool_records) and set(pool)==set(families)
    actual={r['row']:r for r in rows}
    assert len(actual)==len(rows)==len(query_index)==len(family_index)
    expected_row=0
    for qi,q in enumerate(sorted(pool)):
        candidates=sorted(pool[q]['candidates'],key=lambda c:(c['baseline_rank'],c['key']))
        assert len({c['key'] for c in candidates})==len(candidates)
        for candidate in candidates:
            r=actual[expected_row]
            assert (r['row'],r['query'],r['candidate_key'],r['baseline_rank'])==(
                expected_row,q,candidate['key'],candidate['baseline_rank'])
            assert int(query_index[expected_row])==qi
            assert int(family_index[expected_row])==int(families[q])
            expected_row+=1
    assert expected_row==len(actual)
    return {'rows_reconstructed':expected_row,'queries_reconstructed':len(pool),
            'score_candidate_mapping_exact':True,'prefit_family_mapping_exact':True}

def synthetic_checks():
    assert rank_expectation([['a','b']], 'a')['top1']==.5
    assert math.isclose(rank_expectation([['a','b']], 'a')['mrr25'],.75)
    blocks=[[str(i)] for i in range(24)]+[['target','x']]
    assert math.isclose(rank_expectation(blocks,'target')['mrr25'],1./50)
    rows=[{'row':0,'candidate_key':'valid','baseline_rank':2},
          {'row':1,'candidate_key':'invalid','baseline_rank':1}]
    assert ranking_blocks(rows,np.array([-100.,0.]),np.array([True,False]))==[['valid'],['invalid']]
    assert ranking_blocks(rows,np.zeros(2),np.zeros(2,bool))==[['invalid'],['valid']]
    rows=[{'row':i,'candidate_key':str(i),'baseline_rank':i+1} for i in range(3)]
    # Anchoring forbids transitive chains of pairwise-near scores.
    assert list(map(len,ranking_blocks(rows,np.array([0.,-.75e-7,-1.5e-7]),np.ones(3,bool))))==[2,1]
    assert rank_expectation([['other']],'absent')['mrr25']==0
    pool=[{'id':'q','candidates':[{'key':'b','baseline_rank':2},{'key':'a','baseline_rank':1}]}]
    mapped=[{'row':i,'query':'q','candidate_key':k,'baseline_rank':i+1} for i,k in enumerate(('a','b'))]
    verify_row_mapping(mapped,pool,{'q':7},np.array([0,0]),np.array([7,7]))
    for bad_rows,bad_families in (([dict(mapped[0],candidate_key='b'),mapped[1]],np.array([7,7])),
                                  (mapped,np.array([7,8]))):
        try:verify_row_mapping(bad_rows,pool,{'q':7},np.array([0,0]),bad_families)
        except AssertionError:pass
        else:raise AssertionError('Altered candidate/family mapping was accepted')
    return {'expected_ties':True,'rank25_boundary':True,'invalid_tail_and_fallback':True,
            'nontransitive_tie_chain':True,'absent_target_zero':True,
            'reconstructed_mapping_rejects_candidate_or_family_changes':True}

def aggregate(records,arm,ids):
    if not ids:return {'n':0,'mrr25':None,'top1_expected':None,'top1_rate':None}
    mrr=[records[q][arm]['mrr25'] for q in ids];top=[records[q][arm]['top1'] for q in ids]
    return {'n':len(ids),'mrr25':float(np.mean(mrr)),'top1_expected':float(sum(top)),
            'top1_rate':float(np.mean(top))}

def contrast(records,truth,other,ids):
    if not ids:return {'n':0,'delta_mrr25':None,'net_top1_expected':None,'rescue_murcko_groups':0}
    dm=np.array([records[q]['FULL']['mrr25']-records[q][other]['mrr25'] for q in ids])
    dt=np.array([records[q]['FULL']['top1']-records[q][other]['top1'] for q in ids])
    families={truth[q]['family'] for q,d in zip(ids,dt) if d>1e-12}
    return {'n':len(ids),'delta_mrr25':float(dm.mean()),'net_top1_expected':float(dt.sum()),
            'top1_gain_identities':int((dt>1e-12).sum()),'top1_loss_identities':int((dt < -1e-12).sum()),
            'rescue_murcko_groups':len(families)}

def bootstrap_mrr(records,truth,other,ids):
    grouped=collections.defaultdict(list)
    for q in ids:grouped[truth[q]['family']].append(records[q]['FULL']['mrr25']-records[q][other]['mrr25'])
    groups=[np.asarray(v,float) for _,v in sorted(grouped.items())]
    sums=np.array([v.sum() for v in groups]);counts=np.array([len(v) for v in groups])
    rng=np.random.default_rng(20261117);values=[]
    for _ in range(1000):
        index=rng.integers(len(groups),size=len(groups));values.append(sums[index].sum()/counts[index].sum())
    return {'replicates':1000,'unit':'Murcko family','seed':20261117,'descriptive_only':True,
            'percentile95_delta_mrr25':np.quantile(values,[.025,.975]).tolist()}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);args=parser.parse_args()
    manifest_path=resolve(args.manifest);manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    trainer=HERE/'data/trainer';summary_path=trainer/'SUMMARY.json'
    assert sha(summary_path)==manifest['trainer_summary_sha256']
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    assert summary['status']=='COMPLETE_THREE_ARMS_SCORES_FROZEN_NO_DEV_LABELS'
    assert set(summary['predictions'])==set(ARMS)
    assert sha(trainer/'FREEZE.json')==summary['freeze_sha256']
    freeze=json.loads((trainer/'FREEZE.json').read_text(encoding='utf-8'))
    assert sha(HERE/'model.py')==freeze['model_sha256'] and sha(HERE/'trainer.py')==freeze['trainer_sha256']
    inputs={}
    for role in ('dev_truth','dev_feature_rows','baseline'):
        r=manifest[role];p=resolve(r['path']);assert sha(p)==r['sha256'];inputs[role]=p
    assert inputs['dev_truth']==(HERE/'data/dev_truth.json').resolve()
    assert inputs['dev_feature_rows']==(HERE/'data/dev_feature_rows.jsonl').resolve()
    assert inputs['baseline']==(ROOT/'.cache/r80_polarity/remote_v1/r80_blind_rankings.csv').resolve()
    predictions={};row_ids=None;valid=None
    for arm in ARMS:
        p=trainer/f'{arm}_scores.npz';assert sha(p)==summary['predictions'][arm]
        with np.load(p,allow_pickle=False) as z:
            score=z['score'];rid=z['row_id'];vv=z['valid'].astype(bool)
        assert score.shape==rid.shape==vv.shape==(summary['development_rows'],) and np.isfinite(score).all()
        assert np.array_equal(rid,np.arange(len(rid)))
        if row_ids is not None:assert np.array_equal(rid,row_ids) and np.array_equal(vv,valid)
        row_ids,valid=rid,vv;predictions[arm]=score
    gate=json.loads((trainer/'PREFIT_GATE.json').read_text(encoding='utf-8'))
    assert gate['status']=='PASS_EFFECTIVE_BEFORE_FIT'
    assert sha(trainer/'PREFIT_EFFECTIVITY.npz')==gate['mask_sha256']
    with np.load(trainer/'PREFIT_EFFECTIVITY.npz',allow_pickle=False) as z:
        effective=z['effective'];effective_query=z['query_id'];effective_family=z['family_id']
        assert np.array_equal(z['row_id'],row_ids)
    assert effective.shape==effective_query.shape==effective_family.shape==valid.shape
    # Seal the full producer chain before trusting an evaluator-side row map.
    linked={}
    def pinned_json(path,expected_hash):
        assert sha(path)==expected_hash;linked[str(path.relative_to(HERE))]=expected_hash
        return json.loads(path.read_text(encoding='utf-8'))
    producer_manifest=pinned_json(HERE/'data/trainer_manifest.json',freeze['manifest_sha256'])
    feature_freeze=pinned_json(HERE/'FEATURE_FREEZE.json',producer_manifest['feature_freeze_sha256'])
    curation_summary=pinned_json(HERE/'CURATION_SUMMARY.json',feature_freeze['curation_summary_sha256'])
    curation_manifest=pinned_json(HERE/'data/curation_manifest.json',curation_summary['curation_manifest_sha256'])
    for name in ('dev_pool.jsonl','dev_groups.json','dev_truth.json'):
        p=HERE/'data'/name;expected=curation_manifest['artifacts'][name]['sha256']
        assert sha(p)==expected;linked[str(p.relative_to(HERE))]=expected
        if name!='dev_truth.json':assert expected==feature_freeze['inputs'][name]
    rows=[json.loads(line) for line in inputs['dev_feature_rows'].read_text(encoding='utf-8').splitlines() if line]
    pool_records=[json.loads(line) for line in (HERE/'data/dev_pool.jsonl').read_text(encoding='utf-8').splitlines() if line]
    frozen_families=json.loads((HERE/'data/dev_groups.json').read_text(encoding='utf-8'))
    mapping_check=verify_row_mapping(rows,pool_records,frozen_families,effective_query,effective_family)
    assert curation_summary['dev_pool_input_rows']==30743
    assert mapping_check['rows_reconstructed']==curation_summary['dev_pool_output_candidates']==summary['development_rows']
    assert mapping_check['queries_reconstructed']==301
    out=HERE/'data/evaluation';assert not out.exists(),'Preserve earlier evaluated attempt';out.mkdir(parents=True)
    evalfreeze={'manifest_sha256':sha(manifest_path),'code_sha256':sha(__file__),
                'trainer_summary_sha256':sha(summary_path),'inputs':{k:sha(v) for k,v in inputs.items()},
                'prediction_hashes':summary['predictions'],'prefit_mask_sha256':gate['mask_sha256'],
                'before_reading_development_truth':True,'synthetic_checks':synthetic_checks(),
                'tie_tolerance':TOL,'gate_delta_mrr25':.005,'gate_net_top1':3,'gate_rescue_murcko':3,
                'metric_helper_sha256':sha(ROOT/'tools/metric_key.py'),
                'frozen_producer_chain':linked,'row_mapping_check':mapping_check}
    save(out/'FREEZE.json',evalfreeze)
    # New metrics are associated with the previously observed truths only here.
    truth=json.loads(inputs['dev_truth'].read_text(encoding='utf-8'))
    assert len(truth)==301 and all(isinstance(r['key'],str) and len(r['key'])==14 for r in truth.values())
    assert len({r['key'] for r in truth.values()})==301,'Do not count multiple views of one identity as independent'
    truth={q:dict(r,family=(r.get('family') or r.get('scaffold') or 'ACYCLIC')) for q,r in truth.items()}
    assert len(rows)==len(row_ids) and {r['row'] for r in rows}==set(row_ids.tolist())
    by_query=collections.defaultdict(list)
    for r in rows:by_query[r['query']].append(r)
    assert all(int(r['valid_views'])>0 for r in rows if valid[r['row']])
    assert set(by_query)==set(truth);ids=sorted(truth)
    effective_ids=[];zero_ids=[];fallback_ids=[];records={}
    for qi,q in enumerate(ids):
        r=by_query[q];ii=np.array([v['row'] for v in r],int)
        assert np.all(effective_query[ii]==qi) and len(np.unique(effective_family[ii]))==1
        assert len({v['candidate_key'] for v in r})==len(r)
        if effective[ii].any():effective_ids.append(q)
        if all(v['zero_spectral_support'] for v in r):zero_ids.append(q)
        if not valid[ii].any():fallback_ids.append(q)
        records[q]={arm:rank_expectation(ranking_blocks(r,predictions[arm],valid),truth[q]['key']) for arm in ARMS}
        base=[[v['candidate_key']] for v in sorted(r,key=lambda v:(v['baseline_rank'],v['candidate_key']))]
        records[q]['POOL_BASELINE']=rank_expectation(base,truth[q]['key'])
        records[q]['in_pool']=truth[q]['key'] in {v['candidate_key'] for v in r}
    assert len(effective_ids)==gate['development']['query_id_effective']
    # The only historical 500-row source: discard non-301 rows before accessing
    # or splitting their SMILES values. No protected candidates are canonicalized.
    from rdkit import rdBase
    assert rdBase.rdkitVersion=='2026.03.3'
    sys.path.insert(0,str(ROOT/'tools'));from metric_key import metric_key
    canonical=functools.lru_cache(maxsize=None)(metric_key)
    baseline_seen=set();invalid_baseline_slots=0
    with inputs['baseline'].open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            q=row['molecule_id']
            if q not in truth:continue
            assert q not in baseline_seen;baseline_seen.add(q)
            slots=[s.strip() for s in row['smiles'].split(';') if s.strip()]
            assert 1<=len(slots)<=25
            keys=[]
            for s in slots:
                if time.process_time()-CPU0>600:raise TimeoutError('Evaluation CPU cap600seconds')
                key=canonical(s);keys.append(key);invalid_baseline_slots+=key is None
            first=next((i for i,k in enumerate(keys,1) if k==truth[q]['key']),0)
            records[q]['V589']={'mrr25':1./first if first else 0.,'top1':float(first==1),
                               'rank_min':first,'rank_max':first}
    assert baseline_seen==set(truth)
    contrasts={arm:contrast(records,truth,arm,ids) for arm in ('BAG','PERM','FULL_NO_SPECTRUM','POOL_BASELINE','V589')}
    effective_contrasts={arm:contrast(records,truth,arm,effective_ids) for arm in ('BAG','PERM')}
    mechanism=all(contrasts[a]['delta_mrr25']>=.005-1e-12 and contrasts[a]['net_top1_expected']>=3-1e-12
                  and contrasts[a]['rescue_murcko_groups']>=3 and effective_contrasts[a]['delta_mrr25']>0
                  and effective_contrasts[a]['net_top1_expected']>0 for a in ('BAG','PERM'))
    spectral=(contrasts['FULL_NO_SPECTRUM']['delta_mrr25']>0 and contrasts['FULL_NO_SPECTRUM']['net_top1_expected']>0)
    with (out/'per_identity.jsonl').open('x',encoding='utf-8') as stream:
        for q in ids:stream.write(json.dumps({'query':q,'family':truth[q]['family'],
            'prefit_effective':q in effective_ids,'zero_spectral_support':q in zero_ids,
            'fallback_no_valid':q in fallback_ids,**records[q]},allow_nan=False)+'\n')
    all_arms=ARMS+('POOL_BASELINE','V589')
    result={'status':'COMPLETE_DEVELOPMENT_ONLY','identities':301,'candidate_rows':len(rows),
            'pool_truth_coverage':sum(records[q]['in_pool'] for q in ids),'effective_identities':len(effective_ids),
            'fallback_no_valid_identities':len(fallback_ids),'zero_spectral_support_identities':len(zero_ids),
            'metrics':{a:aggregate(records,a,ids) for a in all_arms},'contrasts_full_minus':contrasts,
            'prefit_effective_contrasts':effective_contrasts,
            'zero_spectral_support_metrics':{a:aggregate(records,a,zero_ids) for a in all_arms},
            'descriptive_bootstrap':{a:bootstrap_mrr(records,truth,a,ids) for a in ('BAG','PERM')},
            'mechanism_gate':'EXPLORATORY_PASS' if mechanism else 'NO_PASS',
            'spectral_ablation_direction_positive':spectral,
            'candidate_spectral_signal':bool(mechanism and spectral),
            'integration_or_leaderboard_claim':False,'natural_novelty_claim':False,
            'baseline_allowed_identities_only':301,'baseline_invalid_slots':invalid_baseline_slots,
            'cpu_seconds':time.process_time()-CPU0,'freeze_sha256':sha(out/'FREEZE.json'),
            'private_rows_sha256':sha(out/'per_identity.jsonl'),'cloud_usd':0}
    for role,p in inputs.items():assert sha(p)==evalfreeze['inputs'][role]
    for relative,expected in linked.items():assert sha(HERE/relative)==expected
    assert sha(__file__)==evalfreeze['code_sha256'] and sha(ROOT/'tools/metric_key.py')==evalfreeze['metric_helper_sha256']
    save(HERE/'EVALUATION_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        save(HERE/'EVALUATION_STOPPED.json',{'status':'TECH_INCOMPLETE_PRESERVE_ATTEMPT',
             'error_type':type(error).__name__,'cpu_seconds':time.process_time()-CPU0})
        raise
