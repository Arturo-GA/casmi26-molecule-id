"""Small synthetic census contracts, no models, public search jobs or answers."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import ast,copy,hashlib,importlib.util,json,sys,time,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

runner=load('r70_census_runner_test',HERE/'census_runner.py')
public=ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi'
pkg=types.ModuleType('r70_synthetic_casmi');pkg.__path__=[str(public)];sys.modules[pkg.__name__]=pkg
chem=load(pkg.__name__+'.chem',public/'chem.py')
derive=load(pkg.__name__+'.derive',public/'derive.py')
derive.derive=runner.forbidden_operation;derive.apply_transform=runner.forbidden_operation
tests=[]
_,pins,receipt=runner.source_preflight(ROOT/'experiments/r69_fresh_mass_confirmation/upload/public_0480.ipynb')
assert pins['added_rows']==751 and pins['added_keys']==469
assert receipt['notebook_cells_executed'] is False
tests.append('exact_notebook_B64_library_helpers_compile_and_query_source_pins')

cfg=SimpleNamespace(n_analog=100,gen_n_analog=6,gen_min_sim=.3,gen_max_per_parent=60,
  gen_max_total=150,gen_tol_da=.004,ppm_win=10.,max_query_spectra=16)
mass=np.full(100,100.-chem.MASS['O']);mass[:6]=100.-7.1234567
lib=SimpleNamespace(struct_mass=mass,struct_key=np.array(['fixture_key'+str(i) for i in range(100)],object),
  struct_smiles=np.array(['CCO']*100,object))
analogs=[(i,.99-i*.005,float(100.-mass[i]),False) for i in range(100)]
class Allow:
    def forbidden(self,*args):return False

def expected_for(aa,ll,visited=6,cap=False):
    chosen=[a for a in aa if a[1]>=cfg.gen_min_sim][:6]
    return dict(query_id='synthetic',target_mass=100.,analog_count=len(aa),accepted_total_cap_reached=cap,
      parents=[dict(sid=int(a[0]),parent_rank=i+1,similarity=float(a[1]),delta_da=100.-float(ll.struct_mass[a[0]]),
        tol_da=.004,max_steps=2,max_per_parent=60,
        matching_combos=len(derive.matching_transforms(100.-float(ll.struct_mass[a[0]]),.004,2)),parent_smiles='CCO')
        for i,a in enumerate(chosen[:visited])])

exp=expected_for(analogs,lib)
result=runner.census_query(analogs,100.,lib,cfg,derive.matching_transforms,exp,Allow())
assert result['original_selected_sids']==list(range(6))
assert result['hypothetical_selected_sids']==list(range(6,12))
assert result['replacement_ranks']==list(range(7,13)) and result['replacements_available']==6
assert result['original_feasible_selected']==0 and result['later_compatible_count']==94
assert not derive._RXN
tests.append('original_mass_grammar_only_selects_first6_later_feasible_without_products')
same=copy.deepcopy(lib);same.struct_mass=np.full(100,100.-chem.MASS['O'])
aa=[(i,a[1],float(100.-same.struct_mass[i]),False) for i,a in enumerate(analogs)]
result_same=runner.census_query(aa,100.,same,cfg,derive.matching_transforms,expected_for(aa,same),Allow())
assert result_same['original_selected_sids']==result_same['hypothetical_selected_sids']==list(range(6))
assert not result_same['has_replacement_beyond_top6']
tests.append('already_feasible_top6_stays_identical_not_tautological_opportunity')

verified=0
for qi in range(40):
    visited=4 if qi==38 else (3 if qi==39 else 6)
    historical=expected_for(analogs,lib,visited,cap=visited<6)
    r=runner.census_query(analogs,100.,lib,cfg,derive.matching_transforms,historical,Allow())
    verified+=r['historical_parent_records_verified']
assert verified==235
tests.append('40query_235historical_parent_prefixes_with_early_cap150_are_valid')

mutations=[]
for key,value in [('sid',9),('parent_rank',2),('similarity',exp['parents'][0]['similarity']+1e-12),
                  ('delta_da',5.),('tol_da',.005),('matching_combos',999)]:
    bad=copy.deepcopy(exp);bad['parents'][0][key]=value;mutations.append((key,bad))
bad=expected_for(analogs,lib,4,cap=False);mutations.append(('missing_without_cap',bad))
for label,bad in mutations:
    try:runner.census_query(analogs,100.,lib,cfg,derive.matching_transforms,bad,Allow())
    except AssertionError:pass
    else:raise AssertionError('Mutation accepted: '+label)
class Block:
    def forbidden(self,*args):return True
try:runner.census_query(analogs,100.,lib,cfg,derive.matching_transforms,exp,Block())
except AssertionError:pass
else:raise AssertionError('Masked parent accepted')
tests.append('exact_historical_sid_rank_similarity_mass_tolerance_combo_and_mask_fail_closed')

# Exercise the ACTUAL three original Engine methods with a small invented library.
# Extracting those methods avoids importing FPNet, pool, torch, or any weights.
source=(public/'engine.py').read_bytes().decode('utf-8');assert hashlib.sha256(source.encode()).hexdigest()==runner.ENGINE_SHA
tree=ast.parse(source);klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Engine')
methods=[copy.deepcopy(n) for n in klass.body if isinstance(n,ast.FunctionDef) and n.name in ('__init__','_reps','analogs')]
assert len(methods)==3
small_class=ast.ClassDef(name='Engine',bases=[],keywords=[],body=methods,decorator_list=[])
module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),small_class],type_ignores=[])
ast.fix_missing_locations(module)
scope=dict(np=np,time=time,NP_LIBS=np.array([2]),merge_spectra=lambda pairs:pairs[0],
  spmod=SimpleNamespace(search_shift=lambda qm,qp,cidx,shift,*args:1.-np.asarray(cidx)*.005))
exec(compile(module,'exact_engine_analogs_fixture','exec'),scope)
ll=SimpleNamespace(sid=np.arange(100),mode=np.ones(100,np.int8),lib=np.zeros(100,np.int8),
  n_clean=np.full(100,10),smass=np.full(100,100.-chem.MASS['O']),off=np.arange(101),
  mz=np.ones(100),it=np.ones(100),prep=lambda mz,it,cfg:(mz,it))
search=SimpleNamespace(analog_win=200.,tol=.01,ppm_tol=20.,floor=.002,topk=256,power=1.,ent_weight=True)
cfg.analog_query='merged';cfg.search=search
engine=scope['Engine'](ll,None,None,cfg,bank=None,verbose=False)
got=engine.analogs([dict(mz=np.array([50.]),it=np.array([1.]),mode=1)],100.)
assert len(got)==100 and [a[0] for a in got]==list(range(100))
assert engine.bank is engine.pool is engine.train_fp is None
tests.append('exact_Engine_init_reps_analogs_operate_without_models_pool_or_fingerprints')

sub=pd.DataFrame([dict(collision_energy_ev=np.array([20.,40.]),ms2_mzs=np.array([40.,50.]),
  ms2_normalized_intensities=np.array([.5,1.]),ionization_mode='positive',adduct='[M+H]+',precursor_mz=101.) for _ in range(20)])
spectra=runner.prepare_spectra(sub)
assert len(spectra)==20 and len(spectra[:cfg.max_query_spectra])==16
assert all(s['ce']==30. and s['ce_n']==2 and s['mode']==1 for s in spectra)
assert not derive._RXN
tests.append('cell39_query_fields_retained_then_Engine_run_first16_limit_applied')
out=HERE/'checks';out.mkdir(exist_ok=True)
report=dict(status='PASS_SYNTHETIC_CENSUS_CONTRACTS',tests=tests,queries_synthetic=40,
  historical_records_synthetic=235,real_queries_loaded=False,labels_loaded=False,models_loaded=False,
  gpu_used=False,product_generation_executed=False,runner_sha256=runner.sha(HERE/'census_runner.py'),
  test_sha256=runner.sha(__file__),original_engine_sha256=runner.ENGINE_SHA)
(out/'CENSUS_TEST_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
