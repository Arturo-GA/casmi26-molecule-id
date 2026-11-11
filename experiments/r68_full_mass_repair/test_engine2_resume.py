"""CPU1 cache-loader contracts on already sealed blind predictions; no labels."""
import os,sys
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,shutil,time,unittest,uuid
from pathlib import Path
from unittest import mock
HERE=Path(__file__).resolve().parent;V2=HERE/'revisions/v2/upload'
sys.path[:0]=[str(HERE),str(V2)]
import engine2_resume as resume

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=HERE/'checks'/('resume_'+uuid.uuid4().hex[:8]);cls.payload=cls.folder/'payload'
        cls.payload.mkdir(parents=True)
        for name in ('public_0480.ipynb','queries.parquet','sample.csv','reference_mask.json',
                     'reference_identity_lookup.parquet','launch_manifest.json'):
            # Read-only hardlinks; no test mutates these source artifacts.
            os.link(V2/name,cls.payload/name)
        shutil.copyfile(HERE/'ENGINE2_CACHE_FREEZE.json',cls.payload/'engine2_cache_freeze.json')
        for source,dest in resume.CACHE_FILES.items():
            shutil.copyfile(HERE/'output_v2/baseline_observer'/source,cls.payload/dest)
        cls.comp=cls.folder/'comp';cls.comp.mkdir()
        os.link(V2/'queries.parquet',cls.comp/'test.parquet')
        os.link(V2/'sample.csv',cls.comp/'sample_submission.csv')
        cls.code=resume.make_resume_cell32(resume.original_cell(cls.payload))
    def scope(self):
        return dict(COMP=str(self.comp),_R68_EXECUTED_CELLS=[dict(cell=32,
            original_sha256=resume.ORIGINAL_CELL32_SHA256,executed_sha256=resume.text_sha(self.code))])
    def test_static_source_and_cache_contract(self):
        result=resume.validate_cache(self.payload)
        self.assertNotEqual(result['loader_sha256'],result['computation_cell_sha256'])
        self.assertEqual(len(result['lists']),20)
        self.assertNotIn('subprocess',self.code)
        self.assertNotIn('E.main(',self.code)
    def test_byte_tampering_fails_even_when_json_objects_match(self):
        path=self.payload/'engine2_cached_lists.json';original=path.read_bytes()
        try:
            path.write_bytes(original+b'\n')
            with self.assertRaisesRegex(AssertionError,'artifact mismatch'):resume.validate_cache(self.payload)
        finally:path.write_bytes(original)
    def test_query_fingerprint_mismatch_fails(self):
        actual_sha=resume.sha
        with mock.patch.object(resume,'sha',side_effect=lambda p:'0'*64 if Path(p).name=='queries.parquet' else actual_sha(p)):
            with self.assertRaisesRegex(AssertionError,'input mismatch'):resume.validate_cache(self.payload)
    def test_missing_loader_receipt_is_not_accepted(self):
        scope=self.scope();scope['_R68_EXECUTED_CELLS']=[]
        with mock.patch.dict(os.environ,R68_ARM='baseline_observer'):
            with self.assertRaisesRegex(AssertionError,'loader source receipt'):
                resume.resume_engine2(scope,payload=self.payload,root=self.folder/'invalid')
        self.assertNotIn('ENG',scope)
        self.assertFalse((self.folder/'invalid').exists())
    def test_same_exact_cache_loaded_for_both_arms(self):
        prior=None
        for arm in ('baseline_observer','mass_delta_only'):
            root=self.folder/arm;scope=self.scope()
            with mock.patch.dict(os.environ,R68_ARM=arm):
                receipt=resume.resume_engine2(scope,payload=self.payload,root=root)
            self.assertEqual(receipt['status'],'PASS_EXPLICIT_ENGINE2_REUSE')
            self.assertFalse(receipt['computation_executed_this_run'])
            self.assertEqual(receipt['candidate_count'],727)
            self.assertEqual(receipt['remaining_forbidden'],0)
            self.assertEqual(set(scope),{'COMP','_R68_EXECUTED_CELLS','ENG'})
            data=(root/'eng_lists.json').read_bytes()
            self.assertEqual(data,(self.payload/'engine2_cached_lists.json').read_bytes())
            if prior is not None:self.assertEqual(data,prior)
            prior=data
            with mock.patch.dict(os.environ,R68_ARM=arm):
                with self.assertRaisesRegex(AssertionError,'existing Engine2'):
                    resume.resume_engine2(scope,payload=self.payload,root=root)

if __name__=='__main__':
    start=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    record=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,
        elapsed_seconds=time.monotonic()-start,source_sha256=resume.sha(Path(resume.__file__)),
        cpu_threads=1,gpu=False,labels_read=False,reserves_read=False,blind_existing_outputs_only=True,
        cache_sha256=resume.read(HERE/'ENGINE2_CACHE_FREEZE.json')['shared_cache_sha256'])
    (HERE/'checks/ENGINE2_RESUME_TEST_RESULTS.json').write_text(json.dumps(record,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
