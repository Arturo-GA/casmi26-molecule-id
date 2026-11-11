"""Independent synthetic review; no panel values or answers are opened."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import ast,hashlib,importlib.util,json,sys,uuid
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m);return m

runner=module(HERE/'component_runner.py','review_runner')
mask_mod=module(HERE/'component_mask.py','review_mask')
legacy=module(ROOT/'experiments/r61_full_base_contract/mask_references.py','legacy_mask')
sys.modules['legacy_mask']=legacy
sys.modules['metric_key']=SimpleNamespace(metric_key=lambda s:'K0' if s=='unseen_alias' else 'ALLOWED')
results={}

# Execute only the original cell39 sorting AST, with synthetic C and scores.
source=ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_39.py'
tree=ast.parse(source.read_text())
sort_if=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='len(C.pid)')
prior_if=next(
    n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='POOLPOP_MU > 0 and len(scs) > 1')
code=compile(ast.fix_missing_locations(ast.Module(body=sort_if.body[1:]+[prior_if],type_ignores=[])),str(source),'exec')
rng=np.random.default_rng(6711);nchecks=0
for n in (0,1,2,25,60,90):
    for repeat in range(10):
        C=SimpleNamespace(key=[str(x) for x in rng.integers(0,max(1,n),n)],smiles=[str(i) for i in range(n)],
                          formula=['CH4']*n,pid=np.where(rng.random(n)<.3,-1,np.arange(n)))
        scores=rng.integers(-2,3,n).astype(float);pop=rng.random(max(1,n))*10
        ctx=dict(np=np,C=C,score=scores,TOPN=60,POOLPOP_MU=.15,POOL_POP=pop,n_pp=0,
                 smis=[],keys=[],scs=[],forms=[],pids_=[])
        exec(code,ctx)
        chosen,actual=runner.postrank(C,scores,pop)
        assert chosen==list(map(int,ctx['smis']))
        assert np.array_equal(actual,np.array(ctx['scs'],np.float64))
        nchecks+=1
results['source39_postrank']={'status':'PASS','synthetic_cases':nchecks,'same_order_and_scores':True,
                             'formula_gen_suffix_not_exported_by_runner':True}

old=Path.cwd()
fixture_dir=HERE/'checks'/('component_fixture_'+uuid.uuid4().hex[:8])
fixture_dir.mkdir()
with nullcontext(fixture_dir) as d:
    d=Path(d);os.chdir(d)
    spec=dict(query_count=20,withdrawn_count=12,allow_legitimate_generated_targets=True,
              query_to_identity_mapping_included=False,blocked_group_tokens=[f'G{i}' for i in range(12)],
              forbidden_metric_keys=[f'K{i}' for i in range(12)],forbidden_raw_keys=[f'R{i}' for i in range(12)],
              forbidden_smiles_sha256=[hashlib.sha256(b'hash_alias').hexdigest()])
    (d/'reference_mask.json').write_text(json.dumps(spec))
    lookup=[dict(normalized_smiles=f'blocked{i}',group_token=f'G{i}',metric_key=f'K{i}') for i in range(12)]
    lookup += [dict(normalized_smiles='group_alias',group_token='G0',metric_key='OTHER_KEY'),
               dict(normalized_smiles='allowed',group_token='OK',metric_key='OK')]
    pq.write_table(pa.Table.from_pylist(lookup),d/'reference_identity_lookup.parquet')
    mask=mask_mod.RetrievalMask(d)
    assert all(mask.forbidden(s) for s in ['blocked0','group_alias','hash_alias','unseen_alias'])
    assert mask.forbidden('allowed','R0') and not mask.forbidden('allowed','OK')
    main=d/'work';main.mkdir();external=d/'external';external.mkdir()
    st=[dict(sid=i,smiles=f'blocked{i}') for i in range(12)]+[dict(sid=12,smiles='allowed')]
    pq.write_table(pa.Table.from_pylist(st),main/'train_structs.parquet')
    def cache(path,sids):
        pq.write_table(pa.table({'sid':sids,'n_clean':[1]*len(sids)}),path/'spec_meta.parquet')
        np.save(path/'spec_off.npy',np.arange(len(sids)+1,dtype=np.int64))
        for f in ['spec_mz.npy','spec_it.npy']:np.save(path/f,np.arange(len(sids),dtype=np.float32)+1)
    cache(main,list(range(13)));cache(external,list(range(13))+[0,12])
    state=dict(path=str(external),error=None,base_rows=13,added=2,keys=2)
    mask.mask_caches({'_EXTERNAL_REFERENCE_STATE':state})
    assert pq.read_table(main/'spec_meta.parquet')['sid'].to_pylist()==[12]
    assert pq.read_table(external/'spec_meta.parquet')['sid'].to_pylist()==[12,12]
    assert state['base_rows']==1 and state['added']==1 and state['keys']==1
    assert np.array_equal(np.load(main/'spec_mz.npy'),np.array([13.],np.float32))
    assert np.array_equal(np.load(external/'spec_mz.npy'),np.array([13.,15.],np.float32))
    results['csr_and_external_mask']={'status':'PASS','retained_peak_bytes_exact':True,'all_alias_channels':True}
    P=SimpleNamespace(smiles=np.array(['blocked0','group_alias','allowed','unseen_alias']),
                      key=np.array(['K0','OTHER_KEY','OK','UNKNOWN']),
                      key2pid={'K0':0,'OTHER_KEY':1,'OK':2,'UNKNOWN':3},window=lambda target,ppm:np.arange(4))
    mask.install_pool({'P':P,'L':SimpleNamespace(sid=np.array([12,12]))})
    assert P.window(100.,10.).tolist()==[2] and P.window(100.,30.).tolist()==[2]
    residual=[v for k,v in P.key2pid.items() if mask.forbidden(str(P.smiles[v]),str(P.key[v]))]
    assert not residual
    assert 'OTHER_KEY' not in P.key2pid and 'UNKNOWN' not in P.key2pid and P.key2pid.get('OTHER_KEY') is None
    assert P.key2pid['OK']==2
    for key in ['OTHER_KEY','UNKNOWN']:
        try:P.key2pid[key]
        except KeyError:pass
        else:raise AssertionError('Alias reachable by direct index')
    results['pool_windows']={'status':'PASS','remaining_forbidden':0}
    results['key2pid_alias_defense']={'status':'PASS','remaining_forbidden_alias_entries':len(residual),
                                    'get_contains_items_direct_lookup_checked':True}
    e=SimpleNamespace(_last_an=[(12,.8,0.,False)],_last_gen=[dict(parent=12)])
    C=SimpleNamespace(pid=np.array([2,-1]),smiles=['allowed','blocked0'],key=['OK','K0'])
    mask.audit_run(e,C,'synthetic','baseline') # a regenerated blocked key must remain legal
    try:
        mask.audit_run(SimpleNamespace(_last_an=[(0,.8,0.,False)],_last_gen=[]),C,'synthetic','baseline')
    except AssertionError:pass
    else:raise AssertionError('Forbidden seed not rejected')
    results['generated_target_and_seed_checks']={'status':'PASS','generated_hidden_key_allowed':True,'hidden_seed_rejected':True}
    os.chdir(old)
results.update(cpu_threads=1,gpu=False,no_panel_or_answers_read=True,
               source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'component_mask.py',HERE/'component_runner.py']})
(HERE/'checks/COMPONENT_REVIEW_RESULTS.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
