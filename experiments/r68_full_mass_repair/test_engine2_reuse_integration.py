"""Execute actual cache loader through actual patched runner, all models stubbed.

This verifies cached identities/provenance and CPU integration, not numerical
model correctness, completed public windows, release readiness or accuracy.
"""
import os,sys
sys.dont_write_bytecode=True
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import builtins,contextlib,hashlib,io,json,time,types,unittest
from pathlib import Path
from unittest import mock
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(HERE/'revisions/v2/upload')]
import engine2_resume,source_preflight,full_audit
from runner_patch import patched_runner
from test_engine2_resume import Contracts as CacheFixtures

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        CacheFixtures.setUpClass();cls.payload=CacheFixtures.payload;cls.comp=CacheFixtures.comp
        cls.folder=CacheFixtures.folder;cls.root=cls.folder/'actual_runner';cls.root.mkdir()
        cls.preflight=source_preflight.check(cls.payload,cls.root/'r68_source_preflight.json')
        cls.calls=[];cls.compiled=[]
        original=(ROOT/'research/r67_class3_generation_audit/source0480/modules/runner.py').read_text(encoding='utf-8')
        cls.patched=patched_runner(original)
        def cell_compile(text,filename,mode,*args,**kwargs):
            checked=builtins.compile(text,filename,mode,*args,**kwargs)
            if not filename.startswith('pipeline_cell_'):return checked
            number=int(filename.rsplit('_',1)[1]);cls.compiled.append(number)
            if number==32:return checked  # ACTUAL CACHE LOADER, never Engine2 inference.
            fixture='pass'
            if number==37:fixture="_EXTERNAL_REFERENCE_STATE={'path':'fixture','error':None};E=object();V=object()"
            if number==39:fixture="""import pandas as pd
te=pd.DataFrame({'molecule_id':list(ENG)})
BASE={x:(ENG[x]['smiles'],ENG[x]['keys'],0.) for x in ENG}
PC={x:{'pc':[]} for x in ENG};PREFUSION_LISTS={}
IS_RERUN=True;candidate_promotion_evidence={}
"""
            return builtins.compile(fixture,filename+'_technical_fixture',mode)
        integration=types.ModuleType('integration')
        integration.mask_main_caches=lambda scope:cls.calls.append('main_cache_fixture')
        integration.install_main=lambda scope:cls.calls.append('main_engine_fixture')
        def finished(scope,root):
            cls.scope=scope;cls.calls.append('finish_fixture')
            assert len(scope['ENG'])==20
        integration.finish_frozen=finished
        exporter=types.ModuleType('export_evidence');exporter.export=lambda *a:cls.calls.append('export_fixture')
        ipy=types.ModuleType('IPython');display=types.ModuleType('IPython.display');display.display=lambda *a,**k:None
        actual_resume=engine2_resume.resume_engine2
        def redirect(scope,*,payload,root):
            assert root=='/kaggle/working'
            cls.calls.append('REAL_ENGINE2_CACHE_LOAD')
            return actual_resume(scope,payload=payload,root=cls.root)
        src=ROOT/'research/r67_class3_generation_audit/source0480/frozen.ipynb'
        argv=sys.argv[:];cwd=Path.cwd()
        try:
            sys.argv=['runner.py',str(src),hashlib.sha256(src.read_bytes()).hexdigest(),str(cls.root)]
            with mock.patch.dict(sys.modules,{'integration':integration,'export_evidence':exporter,'IPython':ipy,'IPython.display':display}),mock.patch.dict(os.environ,R68_PAYLOAD=str(cls.payload),R68_ARM='baseline_observer',R61_COMP=str(cls.comp)),mock.patch.object(engine2_resume,'resume_engine2',redirect),contextlib.redirect_stdout(io.StringIO()):
                exec(builtins.compile(cls.patched,'actual_r68_runner','exec'),{'__name__':'__main__','compile':cell_compile})
        finally:sys.argv=argv;os.chdir(cwd)
        cls.actual_cells={r['cell']:r for r in full_audit.read(cls.root/'r68_executed_frozen_cells.json')}
    def test_real_loader_and_audit_contract(self):
        self.assertEqual(self.calls[0],'REAL_ENGINE2_CACHE_LOAD')
        self.assertEqual(len(self.scope['ENG']),20)
        self.assertFalse(self.scope['_R68_ENGINE2_REUSE']['computation_executed_this_run'])
        self.assertEqual(self.preflight['engine2_execution_mode'],'REUSED_SEALED_V2')
        self.assertTrue(self.preflight['cached_predictions_loaded'])
        self.assertFalse(self.preflight['query_spectra_loaded'])
        for entry in self.preflight['cells']:self.assertEqual(self.actual_cells[entry['cell']],entry)
        with mock.patch.dict(os.environ,R68_ARM='baseline_observer'):
            receipt=full_audit.audit_engine2_reuse(self.root,self.payload,full_audit.read(self.payload/'launch_manifest.json'),self.preflight,self.actual_cells)
        self.assertEqual(receipt['candidate_count'],727)
        self.assertEqual(receipt['status'],'PASS_EXPLICIT_ENGINE2_REUSE')
        self.assertNotEqual(receipt['actual_loader_sha256'],receipt['cached_computation_cell32_sha256'])
        self.assertEqual(engine2_resume.sha(self.root/'eng_lists.json'),receipt['cache_sha256'])
    def test_claiming_recomputation_is_rejected(self):
        path=self.root/'r68_engine2_reuse.json';original=path.read_bytes();value=json.loads(original)
        try:
            value['computation_executed_this_run']=True;path.write_text(json.dumps(value))
            with mock.patch.dict(os.environ,R68_ARM='baseline_observer'),self.assertRaises(AssertionError):
                full_audit.audit_engine2_reuse(self.root,self.payload,full_audit.read(self.payload/'launch_manifest.json'),self.preflight,self.actual_cells)
        finally:path.write_bytes(original)
    def test_old_computation_hash_cannot_impersonate_executed_loader(self):
        cells={k:dict(v) for k,v in self.actual_cells.items()}
        cells[32]['executed_sha256']=engine2_resume.COMPUTATION_CELL32_SHA256
        with mock.patch.dict(os.environ,R68_ARM='baseline_observer'),self.assertRaises(AssertionError):
            full_audit.audit_engine2_reuse(self.root,self.payload,full_audit.read(self.payload/'launch_manifest.json'),self.preflight,cells)

if __name__=='__main__':
    start=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Integration))
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,seconds=time.monotonic()-start,
        cpu_threads=1,gpu=False,labels=False,models_executed=False,actual_cache_loader_executed=True,
        other_pipeline_cells='compiled then replaced by technical fixtures',scientific_validation=False,
        source_hashes={n:engine2_resume.sha(HERE/n) for n in ('runner_patch.py','source_preflight.py','full_audit.py','engine2_resume.py')})
    (HERE/'checks/ENGINE2_REUSE_INTEGRATION_TEST_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
