"""Audit frozen complete-base outputs, then diagnose already observed development."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from datetime import datetime,timezone
from functools import lru_cache
import hashlib,json,importlib.util,time
import numpy as np,pandas as pd,pyarrow as pa,rdkit
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PREV=HERE.parent/'r61_full_base_contract'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,value):(HERE/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def utc():return datetime.now(timezone.utc).isoformat()
def main():
    start=time.monotonic();assert not(HERE/'RESULTS.json').exists()
    build=read(HERE/'BUILD.json');panel=read(HERE/'PANEL_FREEZE.json');out=HERE/'output'
    assert sha(HERE/'PANEL_FREEZE.json')==build['panel_freeze_sha256']
    done=read(out/'r61_complete.json');assert done['status']=='COMPLETE_TECHNICAL_ONLY'
    assert not done['trained'] and not done['new_submission']
    for name,h in done['files'].items():assert sha(out/name)==h,name
    runtime=read(out/'r61_runtime_integrity.json');assert runtime['status']=='PASS_TECHNICAL_ONLY' and not runtime['faults']
    assert runtime['queries']==96 and runtime['two_scorers_applied']
    assert read(out/'r61_remote_preflight.json')['payload_sha256']==build['manifest_sha256']
    receipt=read(out/'v43_execution_receipt.json')
    assert receipt['processed_molecules']==96 and receipt['placeholder_rows']==receipt['main_errors']==0
    assert receipt['test']['sha256']==panel['query_sha256']
    assert all(v['remaining_forbidden']==0 and v['identities_removed']==312 for v in runtime['reference_exclusion'].values())
    frame=pd.read_csv(out/'r61_baseline_0480_masked.csv',dtype=str,keep_default_na=False)
    assert list(frame.columns)==['molecule_id','smiles'] and frame.molecule_id.tolist()==panel['selected_ids']
    assert sha(out/'r61_baseline_0480_masked.csv')==runtime['merge']['output_sha256']
    source=PREV/'upload/metric_key.py';assert rdkit.__version__=='2026.03.3'
    spec=importlib.util.spec_from_file_location('r61_metric',source);metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)
    key=lru_cache(maxsize=200000)(metric.metric_key)
    pred={}
    for mid,s in frame.itertuples(index=False):
        smiles=s.split(';');keys=[key(v) for v in smiles]
        assert len(keys)==25 and None not in keys and len(set(keys))==25,mid
        pred[mid]=(smiles,keys)
    a=pd.read_parquet(out/'neural_public.parquet').set_index(['molecule_id','smiles'])
    b=pd.read_parquet(out/'neural_ours.parquet').set_index(['molecule_id','smiles']).reindex(a.index)
    f=pd.read_parquet(out/'neural_candidate_features.parquet').set_index(['molecule_id','smiles']).reindex(a.index)
    def z(s):
        g=s.groupby(level=0);return (s-g.transform('mean'))/g.transform(lambda x:x.std(ddof=0)).clip(lower=1e-6)
    np.testing.assert_allclose(f.neural_score,.5*z(a.neural_score)+.5*z(b.neural_score),atol=1e-7,rtol=1e-7)
    assert f.neural_ok.all() and np.isfinite(f.neural_score).all()
    freeze=dict(utc=utc(),status='PREDICTIONS_AND_RUNTIME_FROZEN_BEFORE_LABEL_JOIN',
        files=done['files'],runtime_pass=True,queries=96,evaluator_sha256=sha(Path(__file__)),
        manifest_sha256=build['manifest_sha256'])
    save('PREDICTION_FREEZE.json',freeze)
    # Administrative observed targets become available only after the gate above.
    pins=read(PREV/'MASK_V2_SOURCE_FREEZE.json')['files']
    roster_path=ROOT/'experiments/r49_tims_public_reliability/inputs/evaluation_roster.parquet'
    assert sha(roster_path)==pins[roster_path.relative_to(ROOT).as_posix()]
    assert sha(PREV/'SOURCE_ROW_ALIGNMENT.json')==pins['experiments/r61_full_base_contract/SOURCE_ROW_ALIGNMENT.json']
    alignment=read(PREV/'SOURCE_ROW_ALIGNMENT.json')
    roster=pd.read_parquet(roster_path,columns=['outer_index','key','smiles','scaffold_group'])
    assert roster.outer_index.tolist()==alignment['outer_indices']
    roster['molecule_id']=alignment['query_ids'];roster=roster.set_index('molecule_id')
    selected=roster.loc[panel['selected_ids']]
    assert len(selected)==96 and selected.key.nunique()==96
    context=read(out/'r61_candidate_context.json');assert set(context)==set(panel['selected_ids'])
    weights={r['molecule_id']:r for r in panel['roster']};rows=[]
    for i,(mid,truth) in enumerate(selected.iterrows()):
        true_key=key(truth.smiles);assert true_key==truth.key,mid
        smis,keys=pred[mid];rank=keys.index(true_key)+1 if true_key in keys else 0
        context_keys={key(s) for s in context[mid]};invalid_context=None in context_keys
        true_formula=rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(truth.smiles))
        top_formula=rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smis[0]))
        raw=f.xs(mid,level=0)
        rows.append(dict(molecule_id=mid,stratum=weights[mid]['stratum'],weight=weights[mid]['query_weight'],
            scaffold_group=str(truth.scaffold_group),true_key=true_key,true_rank=rank,
            mrr25=1./rank if rank else 0.,top1=int(rank==1),recall25=int(rank>0),
            context_present=int(true_key in context_keys),context_raw_size=len(context[mid]),
            context_invalid=bool(invalid_context),reachable_ranking_error=int(rank>1),
            same_formula_wrong_leader=int(rank!=1 and true_formula==top_formula),
            same_formula_reachable_error=int(rank>1 and true_formula==top_formula),
            library_max=float(raw.library_max.max()),
            ice_candidate_fraction=float(np.isfinite(raw.ice.to_numpy(dtype=float)).mean()),
            gl_candidate_fraction=float(np.isfinite(raw.gl.to_numpy(dtype=float)).mean())))
        if (i+1)%8==0:print('R61 DIAGNOSED',i+1,'/96',flush=True)
    df=pd.DataFrame(rows);assert abs(df.weight.sum()-1)<1e-12
    def summarize(g):
        cols=['mrr25','top1','recall25','context_present']
        return dict(queries=len(g),raw={c:float(g[c].mean()) for c in cols},
            weighted={c:float(np.average(g[c],weights=g.weight)) for c in cols},
            counts={c:int(g[c].sum()) for c in ['top1','recall25','context_present','reachable_ranking_error',
                                              'same_formula_wrong_leader','same_formula_reachable_error']})
    report=summarize(df);groups=sorted(df.scaffold_group.unique());index={g:np.flatnonzero(df.scaffold_group==g) for g in groups}
    values=df[['mrr25','top1','recall25']].to_numpy();w=df.weight.to_numpy();rng=np.random.default_rng(61096);boot=[]
    for _ in range(2000):
        ids=np.concatenate([index[g] for g in rng.choice(groups,len(groups),replace=True)])
        boot.append(np.average(values[ids],weights=w[ids],axis=0))
    intervals=np.quantile(boot,[.025,.975],axis=0)
    top=report['raw']['top1'];recall=report['raw']['recall25'];errors=report['counts']['reachable_ranking_error']
    if top>=.95:decision='SATURATED_PANEL_DO_NOT_TRAIN_RESIDUAL_ON_FEW_ERRORS'
    elif recall<.60:decision='PRIORITIZE_RETRIEVAL_DIAGNOSIS'
    elif recall-top>=.15:decision='CONTROLLED_R63_RANKING_PILOT_HAS_REACHABLE_HEADROOM'
    else:decision='LIMITED_RANKING_HEADROOM_REVIEW_RECOVERY_AND_DOMAIN'
    result=dict(utc=utc(),status='COMPLETE_AUDITED_DEVELOPMENT_DIAGNOSTIC',decision=decision,
        **report,strata={name:summarize(g) for name,g in df.groupby('stratum')},scaffold_groups=len(groups),
        exploratory_weighted_ci95={c:intervals[:,i].tolist() for i,c in enumerate(['mrr25','top1','recall25'])},
        bootstrap_replicates=2000,bootstrap_seed=61096,ranking_errors_below20=errors<20,
        library_similarity_ge087=int((df.library_max>=.87).sum()),high_similarity_needs_identity_review=True,
        simulator_coverage=runtime['simulator_coverage'],seconds=time.monotonic()-start,
        limitations=['Observed timsTOF development; exposed public final weights; no unseen-all-models claim',
                     'No rare-element queries; restricted mass and inherited at-most6 views',
                     'Bounded exported context is not catalogue coverage',
                     'Diagnostic allocation thresholds and CIs are not confirmation of an added model'],
        new_model_trained=False,sealed_reserves_opened=False,competition_submission=False)
    df.to_csv(HERE/'per_query.csv',index=False);save('RESULTS.json',result)
    print(json.dumps({k:result[k] for k in ['status','decision','queries','raw','counts','seconds']},indent=2),flush=True)
if __name__=='__main__':main()
