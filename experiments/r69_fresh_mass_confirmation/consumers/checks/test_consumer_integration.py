"""Run the real frozen runner and cache loader; stub scientific engine execution.

Usage: python -I test_consumer_integration.py --payload <staged R69 payload>
This is a technical contract test, never a numerical experiment or release gate.
"""
import os,sys
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,builtins,contextlib,hashlib,io,json,time,types,unittest,uuid
from pathlib import Path
from unittest import mock

HERE=Path(__file__).resolve().parent
CORE=HERE.parent
parser=argparse.ArgumentParser()
parser.add_argument('--payload',required=True)
args=parser.parse_args()
PAYLOAD=Path(args.payload).resolve()
sys.path[:0]=[str(CORE),str(PAYLOAD)]
import engine2_resume,source_preflight,full_audit
from runner_patch import patched_runner


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Windows sandbox cannot traverse mkdtemp's owner-only ACL. Use an
        # ordinary workspace directory with an unpredictable, exclusive name.
        cls.work=HERE/('runner_contract_'+uuid.uuid4().hex)
        cls.work.mkdir(exist_ok=False)
        cls.root=cls.work/'working';cls.root.mkdir()
        cls.comp=cls.work/'competition';cls.comp.mkdir()
        import shutil,ast,base64
        shutil.copyfile(PAYLOAD/'queries.parquet',cls.comp/'test.parquet')
        shutil.copyfile(PAYLOAD/'sample.csv',cls.comp/'sample_submission.csv')
        cls.preflight=source_preflight.check(PAYLOAD,cls.root/'r68_source_preflight.json')
        outer=json.loads((PAYLOAD/'public_0480.ipynb').read_text(encoding='utf-8'))
        vals={}
        for node in ast.parse(''.join(outer['cells'][11]['source'])).body:
            if isinstance(node,ast.Assign) and len(node.targets)==1:
                target=node.targets[0]
                if isinstance(target,ast.Name) and target.id in ('MODULES','MODULE_SHA256','FROZEN_B64','FROZEN_SHA256'):
                    vals[target.id]=ast.literal_eval(node.value)
                elif isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='MODULES':
                    vals['MODULES'][ast.literal_eval(target.slice)]=ast.literal_eval(node.value)
        frozen=base64.b64decode(vals['FROZEN_B64'],validate=True)
        cls.source=cls.work/'frozen.ipynb';cls.source.write_bytes(frozen)
        cls.patched=patched_runner(vals['MODULES']['runner.py'])
        cls.calls=[];cls.compiled=[]
        def cell_compile(text,filename,mode,*a,**kw):
            compiled=builtins.compile(text,filename,mode,*a,**kw)
            if not filename.startswith('pipeline_cell_'):return compiled
            number=int(filename.rsplit('_',1)[1]);cls.compiled.append(number)
            if number==32:return compiled  # Actual sealed-cache loader, no models.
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
        integration.mask_main_caches=lambda scope:cls.calls.append('masked_cache_fixture')
        integration.install_main=lambda scope:cls.calls.append('engine1_fixture')
        def finish(scope,root):
            cls.scope=scope;cls.calls.append('finish_fixture')
            assert len(scope['ENG'])==40
        integration.finish_frozen=finish
        exporter=types.ModuleType('export_evidence');exporter.export=lambda *a:cls.calls.append('export_fixture')
        ipy=types.ModuleType('IPython');display=types.ModuleType('IPython.display');display.display=lambda *a,**kw:None
        original_resume=engine2_resume.resume_engine2
        def redirect(scope,*,payload,root):
            assert str(root)=='/kaggle/working'
            cls.calls.append('ACTUAL_R69_ENGINE2_REUSE')
            return original_resume(scope,payload=payload,root=cls.root)
        argv=sys.argv[:];cwd=Path.cwd()
        try:
            sys.argv=['runner.py',str(cls.source),hashlib.sha256(frozen).hexdigest(),str(cls.root)]
            with mock.patch.dict(sys.modules,{'integration':integration,'export_evidence':exporter,'IPython':ipy,'IPython.display':display}),mock.patch.dict(os.environ,R68_PAYLOAD=str(PAYLOAD),R68_ARM='baseline_observer',R61_COMP=str(cls.comp)),mock.patch.object(engine2_resume,'resume_engine2',redirect),mock.patch.object(engine2_resume,'load_and_record',redirect),contextlib.redirect_stdout(io.StringIO()):
                exec(builtins.compile(cls.patched,'actual_r69_runner','exec'),{'__name__':'__main__','compile':cell_compile})
        finally:sys.argv=argv;os.chdir(cwd)
        cls.cells={r['cell']:r for r in full_audit.read(cls.root/'r68_executed_frozen_cells.json')}

    def audit(self,cells=None):
        with mock.patch.dict(os.environ,R68_ARM='baseline_observer'):
            return full_audit.audit_engine2_reuse(self.root,PAYLOAD,full_audit.read(PAYLOAD/'launch_manifest.json'),self.preflight,cells or self.cells)

    def mutate_receipt_expect_rejection(self,changes):
        path=self.root/'r68_engine2_reuse.json';original=path.read_bytes()
        try:
            value=json.loads(original);value.update(changes);path.write_text(json.dumps(value))
            with self.assertRaises(AssertionError):self.audit()
        finally:path.write_bytes(original)

    def test_real_runner_loader_and_inherited_audit(self):
        receipt=self.audit()
        self.assertEqual(self.calls[0],'ACTUAL_R69_ENGINE2_REUSE')
        self.assertEqual(receipt['queries'],40)
        self.assertEqual(receipt['candidate_count'],1387)
        self.assertFalse(receipt['computation_executed_this_run'])
        self.assertFalse(receipt['cross_run_equality_tested'])
        self.assertEqual(self.preflight['engine2_execution_mode'],'REUSED_SEALED_R69_SINGLE_ORIGIN')
        self.assertTrue(self.preflight['cached_predictions_loaded'])
        self.assertFalse(self.preflight['query_spectra_loaded'])
        for entry in self.preflight['cells']:self.assertEqual(self.cells[entry['cell']],entry)

    def test_false_recomputation_rejected(self):
        self.mutate_receipt_expect_rejection({'computation_executed_this_run':True})

    def test_fictitious_two_origin_claim_rejected(self):
        self.mutate_receipt_expect_rejection({'origin_arm':'baseline_observer','both_original_arms_byte_identical':True})

    def test_wrong_query_count_rejected(self):
        self.mutate_receipt_expect_rejection({'queries':20})

    def test_computation_cannot_impersonate_loader(self):
        cells={k:dict(v) for k,v in self.cells.items()}
        cells[32]['executed_sha256']=self.audit()['cached_computation_cell32_sha256']
        with self.assertRaises(AssertionError):self.audit(cells)

    def test_changed_inherited_artifact_rejected(self):
        path=self.root/'engine2_reused'/'engine2_complete.json';original=path.read_bytes()
        try:
            path.write_bytes(original+b'\n')
            with self.assertRaises(AssertionError):self.audit()
        finally:path.write_bytes(original)

    def test_cell50_untouched_and_eda_skip_preserved(self):
        self.assertEqual(self.cells[50]['original_sha256'],self.cells[50]['executed_sha256'])
        self.assertEqual({x['cell'] for x in self.preflight['cells']},{32,34,48,50})
        self.assertNotIn(20,self.compiled)  # cell index20, not query count.
        self.assertEqual(self.preflight['cell50_policy'],'ORIGINAL_SOURCE_UNCHANGED_ALL40_NONEMPTY_SEALED')


if __name__=='__main__':
    started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,
        seconds=time.monotonic()-started,cpu_threads=1,gpu=False,answer_ledger_loaded=False,
        models_executed=False,actual_cache_loader_executed=True,
        other_pipeline_cells='compiled then replaced with technical fixtures',
        scientific_validation=False,submission_eligibility_established=False,
        payload_manifest_sha256=full_audit.sha(PAYLOAD/'launch_manifest.json'),
        source_sha256={name:full_audit.sha(CORE/name) for name in ('runner_patch.py','source_preflight.py','full_audit.py','engine2_resume.py')})
    (HERE/'CONSUMER_INTEGRATION_TEST_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
