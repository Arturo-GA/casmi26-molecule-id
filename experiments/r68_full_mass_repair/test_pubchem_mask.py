"""Tiny CPU tests on invented records; no competition inputs or weights."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('r68_pubchem_mask_tested', HERE/'pubchem_mask.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class Mask:
    def forbidden(self, smiles, raw_key=''):
        # Two public synthetic spellings of ethanol, not a competition query.
        if smiles == 'INVALID':
            raise AssertionError('Unidentifiable synthetic record')
        return smiles in {'CCO', 'C(C)O'} or raw_key == 'BLOCKED_RAW_ALIAS'

mask = Mask()
passed = []
events = []
original = ['CCO', 'CCC', 'C(C)O', 'CCCC']
priors = {key: np.arange(4, dtype=np.dtype(dtype)) + offset
          for key, dtype, offset in [('ls','float32',0), ('lp','float32',10),
                                     ('sm','uint32',20), ('np','uint8',30),
                                     ('lotus','uint16',40), ('syn','float32',50),
                                     ('src_observed','uint8',60)]}
copies = {key: value.copy() for key,value in priors.items()}
smiles, filtered = module.filter_bundle(original, priors, mask=mask, sink=events.append)
assert smiles == ['CCC', 'CCCC']
for key, value in filtered.items():
    assert np.array_equal(value, copies[key][[1,3]])
    assert value.dtype == copies[key].dtype
    assert np.array_equal(priors[key], copies[key])
assert original == ['CCO', 'CCC', 'C(C)O', 'CCCC']
passed.append('aliases_removed_with_all_priors_aligned_and_original_arrays_untouched')

for bad_smiles, bad_priors in [(['CCC'], {'ls': np.zeros(2)}), (['INVALID'], {})]:
    try:
        module.filter_bundle(bad_smiles,bad_priors,mask=mask,sink=events.append)
    except AssertionError:
        pass
    else:
        raise AssertionError('Fail-fast condition was ignored')
passed.append('prior_misalignment_and_unidentifiable_records_fail_closed')

empty_s, empty_p = module.filter_bundle([], {'sm':np.zeros(0,np.uint32)},mask=mask,sink=events.append)
assert not empty_s and empty_p['sm'].shape == (0,) and empty_p['sm'].dtype == np.uint32
passed.append('empty_windows_preserve_shapes_and_dtype')

# Synthetic tier/delta/growth union: forbidden rows must disappear BEFORE any
# shortlist or popularity union can consume a slot; indices/values stay paired.
worker = {'_W': {}, '_window':lambda target:['CCO','CCC'],
          '_window_bundle':lambda target:(['CCO','CCC','C(C)O','CCCC'],
                                          {'ls':np.array([1000.,2.,999.,1.])})}
exec('def probe_one(task):\n    s,p=_window_bundle(task[1])\n    return s[int(p["ls"].argmax())]\n',worker)
probe = worker['probe_one']
assert probe(('synthetic',100.,None)) == 'CCO'
module.install_worker(worker,mask=mask,sink=events.append)
assert worker['probe_one'] is probe
assert probe(('synthetic',100.,None)) == 'CCC'
assert worker['_window'](100.) == ['CCC']
assert worker['_W']['r68_last_filtered_window']['before_pass1']
try:
    module.install_worker(worker,mask=mask,sink=events.append)
except AssertionError:
    pass
else:
    raise AssertionError('Double installation accepted')
passed.append('worker_filters_before_selection_without_replacing_pickled_probe')

mass = np.array([99.998,100.,100.0001,100.002],dtype=np.float64)
smiles = np.array(['CCCC','CCO','C(C)O','CCCCC'])
keys = np.array(['allow0','block1','block2','allow3'])
pool_events=[]
pids = module.pool_reference_indices(mass,smiles,keys,100.,mask=mask,sink=pool_events.append)
assert pids.tolist() == [0,3]
assert [e['ppm'] for e in pool_events] == [10.,30.]
packed_fp = np.array([[1],[255],[255],[2]],dtype=np.uint8)
assert np.array_equal(packed_fp[pids],np.array([[1],[2]],dtype=np.uint8))
assert int(packed_fp[pids].max()) == 2
passed.append('filtered_primary_empty_activates_30ppm_fallback_and_retains_original_pids')

safe_smiles = np.array(['CCCC','CCC','CCCCCC','CCCCC'])
pids = module.pool_reference_indices(mass,safe_smiles,keys,100.,mask=mask,sink=events.append)
assert pids.tolist() == [1,2]
raw_keys=np.array(['allow0','BLOCKED_RAW_ALIAS','allow2','allow3'],dtype=object)
pids=module.filtered_pool_window(mass,safe_smiles,raw_keys,100.,10.,mask=mask,sink=events.append)
assert pids.tolist()==[2]
passed.append('unchanged_allowed_window_and_raw_alias_gate')

cell=(ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_34.py').read_text()
values={}
for node in ast.parse(cell).body:
    if isinstance(node,ast.Assign):
        for target in node.targets:
            if isinstance(target,ast.Name) and target.id in module.SOURCE_PINS:
                values[target.id]=ast.literal_eval(node.value)
core,patch,runner,receipt=module.patch_pubchem_sources(values['CORE'],values['V17_PATCH'],values['RUNNER'])
assert core == values['CORE']
assert patch.startswith(values['V17_PATCH'])
assert 'pfp[a:b]' not in runner and 'pfp[_r68_pool_pids]' in runner
assert runner.count('pool_reference_indices(pmass,') == 1
assert receipt['covers_stores'] == ['tier','delta_pc','growth_pc']
assert receipt['generated_proposals_filtered'] is False
try:
    module.patch_pubchem_sources(core+'\n',values['V17_PATCH'],values['RUNNER'])
except AssertionError:
    pass
else:
    raise AssertionError('Source drift accepted')
passed.append('exact_source_patches_compile_and_source_drift_rejected')

code48=(ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_48.py').read_text()
patched48=module.patch_backfill_cell(code48)
_,backfill_receipt=module._patch_backfill_source(code48)
assert patched48.count("stage='dreams_mass_fill_before_selection'")==1
assert patched48.index('_mass_candidates = _r68_filter_retrieved') < patched48.index('_revised = safe_extend(_revised, _mass_candidates)')
assert "_clean = safe_extend(_original, [])" in patched48
assert "_revised = safe_extend(_clean, _extras)" in patched48
try:
    module.patch_backfill_cell(code48+'\n')
except AssertionError:
    pass
else:
    raise AssertionError('Backfill source drift accepted')
generated_original=['CCO']
retrieved_fallback=module.filter_retrieved_smiles(['C(C)O','CCCC'],mask=mask,sink=events.append,stage='synthetic_dreams')
assert generated_original==['CCO'] and retrieved_fallback==['CCCC']
passed.append('dreams_filtered_before_fill_without_filtering_legitimate_generated_list')

patched34=module.patch_pubchem_cell(cell)
assert isinstance(patched34,str) and isinstance(patched48,str)
assert patched34.index('_r68_patch_pc_sources(CORE,') < patched34.index("open('/kaggle/working/probe_core2.py'")
assert "'/kaggle/working/pc_lists.json', '4']" not in patched34
assert "'/kaggle/working/pc_lists.json', '1']" in patched34
assert "raise RuntimeError('R68 masked PubChem channel failed') from e" in patched34
assert 'r68_pubchem_source_patch.json' in patched34
assert 'r68_backfill_source_patch.json' in patched48
passed.append('adapter_cell_strings_compile_hook_before_write_one_worker_and_fail_fast')

# Execute only the exact public window function on four invented rows. This
# checks the combined tier/delta/growth layout, not model inference.
bundle_node=[n for n in ast.parse(values['V17_PATCH']).body
             if isinstance(n,ast.FunctionDef) and n.name=='_window_bundle']
assert len(bundle_node)==1
assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_window'
               for n in ast.walk(bundle_node[0]))
def make_store(name, strings, popularity):
    encoded=[s.encode('ascii') for s in strings]
    off=np.r_[0,np.cumsum([len(x) for x in encoded])].astype(np.int64)
    return {'name':name,'mass':np.full(len(strings),100.,dtype=np.float64),
            'off':off,'buf':np.frombuffer(b''.join(encoded),dtype=np.uint8).copy(),
            'ls':np.asarray(popularity,np.float32),'lp':np.zeros(len(strings),np.float32)}
stores=[make_store('tier',['CCO','CCC'],[1000,2]),
        make_store('delta_pc',['C(C)O'],[999]),
        make_store('growth_pc',['CCCC'],[1])]
store_hashes=[hashlib.sha256(s['buf'].tobytes()+s['off'].tobytes()).hexdigest() for s in stores]
def forbidden_single_window(target):
    raise AssertionError('Exact union must not call masked legacy _window')
exact_scope={'np':np,'_W':{'pc_stores':stores},'PPM':10.,'_window':forbidden_single_window}
exec(compile(ast.Module(body=bundle_node,type_ignores=[]),'exact_public_window_fixture','exec'),exact_scope)
before,prior_before=exact_scope['_window_bundle'](100.)
assert before==['CCO','CCC','C(C)O','CCCC']
module.install_worker(exact_scope,mask=mask,sink=events.append)
after,prior_after=exact_scope['_window_bundle'](100.)
assert after==['CCC','CCCC']
for key in prior_before:
    assert np.array_equal(prior_after[key],prior_before[key][[1,3]])
assert exact_scope['_W']['last_window_counts']=={'tier':2,'delta_pc':1,'growth_pc':1}
assert store_hashes==[hashlib.sha256(s['buf'].tobytes()+s['off'].tobytes()).hexdigest() for s in stores]
passed.append('exact_public_union_function_never_calls_legacy_window_and_filters_all_stores_once')

chain=module.preflight_pubchem_sources(ROOT/'experiments/r61_full_base_bridge96/upload/public_0480.ipynb')
assert chain['status']=='PASS_PUBCHEM_DREAMS_SOURCE_CHAIN'
assert chain['source_patch_receipt']==receipt
assert chain['backfill_body_receipt']==backfill_receipt
passed.append('actual_outer_notebook_b64_to_emitted_pubchem_and_dreams_sources_verified')

report=dict(status='PASS_SYNTHETIC_CPU',tests=passed,events=len(events),
            source_patch_receipt=receipt,backfill_patch_receipt=backfill_receipt,
            source_chain_preflight=chain,
            module_sha256=hashlib.sha256((HERE/'pubchem_mask.py').read_bytes()).hexdigest(),
            test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            real_data_read=False,models_executed=False,gpu_used=False)
checks=HERE/'checks';checks.mkdir(exist_ok=True)
(checks/'PUBCHEM_MASK_TESTS.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
