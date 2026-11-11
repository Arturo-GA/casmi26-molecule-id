"""Answer-free final R69 technical audit; no scientific scoring or network."""
import os,sys
sys.dont_write_bytecode=True
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections,hashlib,importlib.util,json,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import rdkit
HERE=Path(__file__).resolve().parent;C=HERE.parent;R69=C.parent;P=C/'upload';O=C/'output_v1'
ARMS=('baseline_observer','mass_delta_only')
MANIFEST='71b164e1a7ba3f05b186cba3b9573e4f31e98f1c84eabffa976fbbd71f1031dc'
PATCH='2da6c1d804127652286107c799870fe54850119486b1a3d802567ebda7004c0a'
sys.path.insert(0,str(P))
from component_mask import RetrievalMask
from metric_key import metric_key
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def main():
    start=time.monotonic();assert rdkit.__version__=='2026.03.3'
    assert sha(P/'launch_manifest.json')==MANIFEST
    m=read(P/'launch_manifest.json');build=read(C/'BUILD.json')
    assert build['manifest_sha256']==MANIFEST and m['n_queries']==40 and m['n_spectra']==137
    for n,h in m['files'].items():assert sha(P/n)==h,n
    assert sha(P/'generation_patch.py')==PATCH
    sample=pd.read_csv(P/'sample.csv',dtype=str,keep_default_na=False);ids=sample.molecule_id.tolist()
    assert len(ids)==len(set(ids))==40 and (sample.smiles=='').all()
    assert pq.ParquetFile(P/'queries.parquet').metadata.num_rows==137
    mask=RetrievalMask(P);assert len(mask.groups)==24
    spec=importlib.util.spec_from_file_location('read_only_handoff_gate',R69/'bounded_handoff_v2.py')
    handoff=importlib.util.module_from_spec(spec);spec.loader.exec_module(handoff)
    arms={};traces={};finals={};runtime={};execution={};integrity={};hashes={};memo={}
    def key(s):
        if s not in memo:memo[s]=metric_key(s)
        assert memo[s],'Invalid accepted structure'
        return memo[s]
    for arm in ARMS:
        d=O/arm;done=read(d/'r68_complete.json');freeze=read(d/'OUTPUT_FREEZE.json')
        assert freeze['complete_sha256']==sha(d/'r68_complete.json')
        assert freeze['manifest_sha256']==MANIFEST and freeze['labels_loaded'] is False
        assert freeze['scientific_evaluation_done'] is False
        for n,h in done['files'].items():
            assert not Path(n).is_absolute() and '..' not in Path(n).parts
            assert sha(d/n)==h,(arm,n)
        handoff.validate_consumer(d,arm,build)
        rt=read(d/'r68_runtime_audit.json');runtime[arm]=rt
        er=read(d/'v43_execution_receipt.json');execution[arm]=er
        assert er['rdkit']=='2026.03.3' and er['main_errors']==0 and er['placeholder_rows']==0
        assert all(er[k]==40 for k in ('output_rows','input_molecules','processed_molecules','main_lists','engine2_lists','pubchem_lists','engine2_nonempty','pubchem_nonempty'))
        it=read(d/'r68_legacy_integrity.json');integrity[arm]=it
        assert it['faults']==[] and it['two_scorers_applied'] and it['sealed_reserves_opened'] is False
        for name in ('ice','gl'):
            x=it['simulator_coverage'][name]
            assert x['messages']==[] and x['scored_queries']==40 and x['n_bad_smiles']==0
            assert x['candidate_rows']==x['scored_candidates']
        trace={r['query_id']:r for r in rows(d/'r68_engine1_trace.jsonl')}
        preds={r['query_id']:r for r in rows(d/'r68_predictions.jsonl')}
        assert set(trace)==set(preds)==set(ids);traces[arm]=trace
        recovered=parents=generated=0;origins=collections.Counter();caps=collections.Counter();gkeys={}
        for mid in ids:
            r=trace[mid];a=r['generation_audit'];assert r['arm']==a['mode']==arm
            assert a['audit_complete'] and not a['observer_errors'] and a['generation_exception'] is None
            assert a['limits']==dict(parents=6,parent_raw_products=60,accepted_total=150,reaction_applications_per_parent=800)
            assert a['gen_steps_semantics_unchanged'] is True
            assert a['source_pins']['hooks']['sha256']=='d0cb1e37566a54bbb3082ccd29579ac47fc2526c5d64ef073dc0e628ee5657e8'
            assert a['source_pins']['derive']['sha256']=='7c1e8c3afb4c17a3ae58fbc6c36fd4cfc552da97b9129c9b46cca3cdc6ee4892'
            assert len(a['parents'])<=6 and len(r['generated_proposals'])<=150
            caps['queries_accepted_cap_reached']+=int(a['accepted_total_cap_reached'])
            for p in a['parents']:
                assert p['raw_returned']<=60 and p['reaction_applications']<=800
                assert p['max_per_parent']==60 and p['max_steps']==2
                assert not mask.forbidden(p['parent_smiles']);parents+=1
                caps['parents_raw_cap_reached']+=int(p['parent_output_cap_reached'])
                caps['parents_reaction_budget_exhausted']+=int(p['reaction_budget_exhausted'])
            accepted=set()
            for p in a['products']:
                expected='corrected_carboxyl_CH3_mass' if arm=='mass_delta_only' and 'carboxyl_CH3' in p['combo'] else 'original_path'
                assert p['origin']==expected;origins[expected]+=1
                if p['status']=='accepted':accepted.add((p['score_key'],p['parent_sid'],tuple(p['combo']),p['raw']))
            gkeys[mid]=set()
            for p in r['generated_proposals']:
                assert p['pid']<0 and p['origin']=='generated'
                assert (p['key'],p['parent_sid'],tuple(p['combo']),p['raw']) in accepted
                assert not mask.forbidden(p['parent_smiles'])
                gkeys[mid].add(key(p['smiles']));generated+=1
            for p in r['recovered_candidates']:
                assert p['pid']>=0 and not mask.forbidden(p['smiles'],p['key']);recovered+=1
        df=pd.read_csv(d/'submission.csv',dtype=str,keep_default_na=False)
        assert list(df)==['molecule_id','smiles'] and df.molecule_id.tolist()==ids
        final={};legitimate=0;sizes=collections.Counter()
        for mid,s in df.itertuples(index=False):
            values=s.split(';');ks=[key(v) for v in values];p=preds[mid]['final_top25']
            assert 1<=len(ks)<=25 and len(set(ks))==len(ks)
            assert [r['smiles'] for r in p]==values and [r['key'] for r in p]==ks
            assert [r['rank'] for r in p]==list(range(1,len(p)+1))
            for v,k,r in zip(values,ks,p):
                blocked=mask.forbidden(v);assert not blocked or k in gkeys[mid]
                assert r['generated_in_engine1']==(k in gkeys[mid]);legitimate+=int(blocked)
            final[mid]=ks;sizes[len(ks)]+=1
        finals[arm]=final
        eng=read(d/'eng_lists.json');assert set(eng)==set(ids)
        assert sum(len(x['smiles']) for x in eng.values())==1387
        assert not any(mask.forbidden(s,k) for x in eng.values() for s,k in zip(x['smiles'],x['keys']))
        arms[arm]=dict(complete_sha256=sha(d/'r68_complete.json'),output_freeze_sha256=sha(d/'OUTPUT_FREEZE.json'),
            hashed_output_files=len(done['files']),queries=40,spectra=137,all_declared_hashes_verified=True,
            recovered_candidates_independently_checked=recovered,parents_independently_checked=parents,
            generated_proposals=generated,engine2_candidates=1387,forbidden_retrieved_found=0,
            final_forbidden_with_same_query_valid_generated_lineage=legitimate,final_length_histogram=dict(sizes),
            generation_origins=dict(origins),generation_caps=dict(caps),elapsed_seconds=done['elapsed_seconds'],
            runtime_gate='PASS',final_csv_sha256=done['files']['submission.csv'])
        hashes[arm]=done['files']
    left,right=(O/a for a in ARMS)
    same=('eng_lists.json','r68_engine2_mask.json','r68_executed_frozen_cells.json','r68_source_preflight.json','r68_pubchem_source_patch.json','r68_backfill_source_patch.json')
    assert all(sha(left/n)==sha(right/n) for n in same)
    origin=[n for n in hashes[ARMS[0]] if n.startswith('engine2_reused/')]
    assert len(origin)==21 and all(hashes[ARMS[0]][n]==hashes[ARMS[1]][n] for n in origin)
    for n in ('runtime_source_sha256','mask_sha256','lookup_sha256','query_sha256','sample_sha256','prior_sha256','source_sha256','engine1_weights'):
        assert runtime[ARMS[0]][n]==runtime[ARMS[1]][n],n
    for n in ('determinism','mounted_input_inventory','source_manifest','train','test','processed_test','pubchem_fpnet_ensemble'):
        assert execution[ARMS[0]][n]==execution[ARMS[1]][n],n
    assert integrity[ARMS[0]]['verified_engine1_weights']==integrity[ARMS[1]]['verified_engine1_weights']
    for mid in ids:
        a,b=(traces[arm][mid] for arm in ARMS)
        assert a['target_mass']==b['target_mass'] and a['recovered_candidates']==b['recovered_candidates']
        pa,pb=(r['generation_audit']['parents'] for r in (a,b))
        for x,y in zip(pa,pb):
            assert all(x[n]==y[n] for n in ('sid','parent_rank','similarity','parent_smiles','delta_da','tol_da','max_steps'))
        if len(pa)!=len(pb):assert a['generation_audit']['accepted_total_cap_reached'] or b['generation_audit']['accepted_total_cap_reached']
    return dict(status='PASS_PAIRED_R69_FINAL_TECHNICAL_REVIEW',utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=MANIFEST,
        arms=arms,queries=40,spectra=137,withdrawn_groups=24,identical_origin_artifacts=21,identical_critical_files=list(same),
        identical_retrieved_candidate_lists=40,source_assets_masks_parent_selection_equal=True,
        changed_final_lists=sum(finals[ARMS[0]][q]!=finals[ARMS[1]][q] for q in ids),changed_leaders=sum(finals[ARMS[0]][q][0]!=finals[ARMS[1]][q][0] for q in ids),
        scientific_intervention='Only mass_delta_only subtracts 2H per carboxyl_CH3 occurrence in matching; no reverse-order branch, source/rules/caps/ranking/weights fixed',
        generation_patch_sha256=PATCH,labels_loaded=False,query_truth_mapping_loaded=False,scientific_evaluation_done=False,
        accuracy_metrics_computed=False,rdkit=rdkit.__version__,cpu_threads=1,gpu_used=False,network_used=False,
        research_only=True,submission_eligibility_established=False,upstream_provenance_resolved=False,
        elapsed_seconds=time.monotonic()-start,audit_script_sha256=sha(__file__))
if __name__=='__main__':
    try:r=main()
    except Exception as e:r=dict(status='BLOCKED_PAIRED_R69_FINAL_TECHNICAL_REVIEW',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),labels_loaded=False,scientific_evaluation_done=False,query_truth_mapping_loaded=False,audit_script_sha256=sha(__file__))
    (HERE/'PAIRED_FINAL_TECHNICAL_REVIEW.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['status'].startswith('PASS_') else 1)
