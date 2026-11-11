"""CPU1 exact Engine2 helper contracts on synthetic inputs; no scientific panel."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',NUMBA_DISABLE_JIT='1')
import ast,hashlib,importlib.util,json,multiprocessing,time,unittest,uuid
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
pv=module(HERE/'source_engine2/pv.py','pv')
legacy=module(ROOT/'experiments/r61_full_base_contract/mask_references.py','legacy_mask')
patch=module(HERE/'engine2_mask.py','r68_mask')

class IdentityFixture:
    groups={'G0'}
    lookup={'hidden':('G0','H'),'hidden_alias':('G0','HA')}
    report={'mask_sha256':'synthetic','lookup_sha256':'synthetic'}
    def forbidden(self,smiles,raw_key=''):
        return smiles in ('hidden','hidden_alias') or raw_key in ('H','HA')

def fixture():
    e=module(HERE/'source_engine2/casmi_engine.py','synthetic_engine2_'+uuid.uuid4().hex[:6])
    P=dict(mass=np.array([100.,100.0002,100.002,101.,110.]),
           keys=np.array(['H','HA','A','B','C'],object),
           smiles=np.array(['hidden','hidden_alias','CCO','CC','C'],object),
           fp=np.array([[128],[64],[32],[16],[8]],np.uint8))
    P['k2i']=pd.Series(np.arange(5),index=P['keys'])
    ids=np.array([0,2,1,3,2,4]);sizes=np.array([2,1,3,2,1,2]);off=np.r_[0,np.cumsum(sizes)].astype(np.int64)
    L=dict(off=off,mz=np.arange(off[-1],dtype=np.float32)+30,it=np.arange(off[-1],dtype=np.float32)+1,
           row_p=ids,smi=P['smiles'][ids],ik=P['keys'][ids],prec=P['mass'][ids]+pv.PROTON,
           nm=P['mass'][ids],pol=np.array([1,1,-1,-1,-1,1],np.int8),tims=np.ones(6,bool))
    e.POOL=P
    return e,P,L

class SequentialPool:
    def __init__(self,*args,**kwargs):pass
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def map(self,fn,items,**kwargs):return list(map(fn,items))

class Contracts(unittest.TestCase):
    def test_csr_windows_indices_features_and_outputs(self):
        e,P,L=fixture();before={k:v.copy() for k,v in P.items() if isinstance(v,np.ndarray)}
        keep=np.array([False,True,False,True,True,True]);expected_off,expected_mz,expected_it=legacy.compact_arrays(
            L['off'].copy(),L['mz'].copy(),L['it'].copy(),keep,inplace=False)
        folder=HERE/'checks'/('synthetic_'+uuid.uuid4().hex[:8]);folder.mkdir(parents=True)
        masked,guard=patch.install_engine2_mask(e.__dict__,L,P,identity_mask=IdentityFixture(),audit_path=folder/'audit.json')
        self.assertEqual(masked['row_p'].tolist(),[2,3,2,4])
        for name,expected in [('off',expected_off),('mz',expected_mz),('it',expected_it)]:
            self.assertTrue(np.array_equal(masked[name],expected))
        for name,value in before.items():self.assertTrue(np.array_equal(P[name],value),name)
        self.assertEqual(e.pool_window(100.,10.).tolist(),[])
        self.assertEqual(e.pool_window(100.,30.).tolist(),[2])
        self.assertTrue(np.array_equal(e.pool_fps(np.array([2])),np.unpackbits(P['fp'][[2]],axis=1)))
        del masked['ik'],masked['smi'] # exact public main continuation
        I=e.build_index(masked)
        for name in ['all','pos','neg']:
            self.assertFalse(set(I[name]['rep_p'])&{0,1})
        lib,ana,anapol=e.molecule_channels(masked,I,[(np.array([30.,35.]),np.array([1.,.5]))],
                                        [100.+pv.PROTON],[1],100.)
        self.assertFalse(set(lib[0])&{0,1});self.assertFalse({x[0] for x in ana+anapol}&{0,1})
        # Model helper only is stubbed; retrieval/channel function AST is original.
        sys.modules['pv_fp']=SimpleNamespace(molecule_logits=lambda *a,**k:None)
        te=pd.DataFrame([dict(molecule_id='SYNTHETIC_Q',ms2_mzs=np.array([30.,35.]),
                             ms2_normalized_intensities=np.array([1.,.5]),precursor_mz=100.+pv.PROTON,
                             adduct='[M+H]+',ionization_mode='positive',collision_energy_ev=20.,instrument_type='timsTOF')])
        mols,recs=e.compute_channels(masked,I,None,te)
        self.assertEqual(recs[0]['cand'].tolist(),[2])
        sample=folder/'sample.csv';pd.DataFrame({'molecule_id':['SYNTHETIC_Q']}).to_csv(sample,index=False)
        original_pool=multiprocessing.Pool;multiprocessing.Pool=SequentialPool
        try:
            subs=e.make_submissions(mols,recs,{'blend':{'SYNTHETIC_Q':np.array([.8])}},sample,workers=1)
        finally:multiprocessing.Pool=original_pool
        self.assertEqual(subs['blend'].iloc[0].smiles.split(';')[0],'CCO')
        self.assertEqual(guard.report['status'],'PASS_ENGINE2_RETRIEVAL_MASK')
        self.assertEqual(guard.report['library']['removed'],2)
        self.assertEqual(len(guard.report['record_checks']),1)
        originals=dict(guard.originals);guard.restore_functions()
        for name,fn in originals.items():self.assertIs(e.__dict__[name],fn)

    def test_wrong_hook_and_tampered_source_fail_closed(self):
        e,P,L=fixture();bad=dict(L);bad.pop('row_p')
        with self.assertRaisesRegex(ValueError,'row_p'):
            patch.install_engine2_mask(e.__dict__,bad,P,identity_mask=IdentityFixture(),audit_path=HERE/'checks/never.json')
        e.pool_window=lambda target,ppm:np.arange(5)
        with self.assertRaises((ValueError,AssertionError)):
            patch.install_engine2_mask(e.__dict__,L,P,identity_mask=IdentityFixture(),audit_path=HERE/'checks/never.json')

    def test_exact_cell32_insertion_and_worker_limit(self):
        source=ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_32.py'
        code=source.read_text();adapted=patch.patch_engine_cell(code)
        self.assertIn('workers=1',adapted);self.assertNotIn('workers=os.cpu_count()',adapted)
        tree=ast.parse(adapted);ctx={}
        # Run only literal/adaptation assignments, never file emission or subprocess.
        names={'ENG_FILES','_r68_old','_r68_new'}
        nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<literal-adapter>','exec'),ctx)
        original=ctx['ENG_FILES']['casmi_engine.py'];altered=original.replace(ctx['_r68_old'],ctx['_r68_new'])
        self.assertLess(altered.index('L["row_p"] ='),altered.index('L, _r68_guard ='))
        self.assertLess(altered.index('L, _r68_guard ='),altered.index('    del L["ik"], L["smi"]'))
        self.assertLess(altered.index('L, _r68_guard ='),altered.index('    I = build_index(L)'))
        fns={n.name:n for n in ast.parse(altered).body if isinstance(n,ast.FunctionDef)}
        for name,pin in patch.FUNCTION_PINS.items():
            self.assertEqual(hashlib.sha256(patch._canonical_ast(fns[name]).encode()).hexdigest(),pin)
        self.assertIn("assert ENG, 'R68 Engine2 channel failed",adapted)

    def test_audited_empty_coverage_is_valid_but_missing_or_bad_mass_is_not(self):
        folder=HERE/'checks'/('coverage_'+uuid.uuid4().hex[:8]);folder.mkdir(parents=True)
        path=folder/'receipt.json'
        receipt=dict(status='PASS_ENGINE2_RETRIEVAL_MASK',record_checks=[
            dict(query_id='TECH_A',candidates=1,remaining_forbidden=0,target_mass=100.,neutral_mass_valid=True),
            dict(query_id='TECH_B',candidates=0,remaining_forbidden=0,target_mass=200.,neutral_mass_valid=True)])
        scope=dict(te=pd.DataFrame({'molecule_id':['TECH_A','TECH_B']}),ENG={'TECH_A':{'smiles':['CCO']}})
        path.write_text(json.dumps(receipt))
        out=patch.audit_engine2_coverage(scope,path)
        self.assertEqual(out['audited_empty_queries'],['TECH_B'])
        self.assertEqual(set(scope['ENG']),{'TECH_A'})
        receipt['record_checks'][1]['neutral_mass_valid']=False
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(AssertionError,'neutral mass'):patch.audit_engine2_coverage(scope,path)
        receipt['record_checks'].pop()
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(AssertionError,'missing/duplicated'):patch.audit_engine2_coverage(scope,path)

    def test_cell48_validation_adaptation_after_pubchem_hook(self):
        source=(ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_48.py').read_text()
        pc=module(HERE/'pubchem_mask.py','r68_pc_for_validation_test')
        masked=pc.patch_backfill_cell(source)
        patched=patch.patch_validation_cell48(masked)
        self.assertIn('_r68_e2_coverage(globals())',patched)
        self.assertIn("stage='dreams_mass_fill_before_selection'",patched)
        self.assertNotIn("assert _active <= set(map(str, ENG))",patched)
        # No expressions or predictions outside the single assertion changed.
        old="assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'"
        new="from engine2_mask import audit_engine2_coverage as _r68_e2_coverage\n_r68_engine2_coverage = _r68_e2_coverage(globals())"
        self.assertEqual(patched.replace(new,old),masked)

if __name__=='__main__':
    start=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    out=HERE/'checks';out.mkdir(exist_ok=True)
    (out/'ENGINE2_MASK_TEST_RESULTS.json').write_text(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun,seconds=time.monotonic()-start,cpu_threads=1,gpu=False,panel_read=False,answers_read=False,
        source_functions_exact=True,stubs=['FP model inference','multiprocessing serial mapping'],
        scope='SYNTHETIC_SOFTWARE_CONTRACTS'),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
