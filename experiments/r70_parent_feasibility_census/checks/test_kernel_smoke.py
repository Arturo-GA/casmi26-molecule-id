"""Model-free wrapper smoke with the real RDKit bootstrap and synthetic runner."""
import os,sys
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,importlib.util,json,shutil,time,unittest,uuid
from pathlib import Path

HERE=Path(__file__).resolve().parent;EXP=HERE.parent;ROOT=EXP.parents[1]
spec=importlib.util.spec_from_file_location('r70_wrapper_test',EXP/'kernel_template.py')
wrapper=importlib.util.module_from_spec(spec);spec.loader.exec_module(wrapper)

SYNTHETIC='''import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--payload',required=True);p.add_argument('--input-root',required=True)
p.add_argument('--output-root',required=True);p.add_argument('--max-seconds',required=True,type=float)
a=p.parse_args();assert 0<a.max_seconds<=1800
out=Path(a.output_root);out.mkdir()
for name in ('r70_analogs.jsonl','r70_census.json'):(out/name).write_text('{}\\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(status='COMPLETE_QUERY_ONLY_PARENT_CENSUS',queries=40,spectra=137,historical_parent_records_verified=235,
 payload_manifest_sha256=sha(Path(a.payload)/'r70_manifest.json'),
 source_sha256='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64',
 generation_executed=False,models_loaded=False,gpu_used=False,labels_loaded=False,submission=False,
 files={n:sha(out/n) for n in ('r70_analogs.jsonl','r70_census.json')})
(out/'r70_complete.json').write_text(json.dumps(r))
'''

class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work=HERE/('fixture_'+uuid.uuid4().hex);cls.work.mkdir()
        inputs=cls.work/'input';inputs.mkdir();payload=inputs/'synthetic_payload';payload.mkdir()
        working=cls.work/'working';working.mkdir()
        shutil.copyfile(ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_02.py',payload/'rdkit_bootstrap.py')
        (payload/'census_runner.py').write_text(SYNTHETIC,encoding='utf-8')
        manifest=dict(experiment='R70_PARENT_FEASIBILITY_CENSUS',n_queries=40,n_spectra=137,
            private=True,submission=False,models_loaded=False,labels_uploaded=False,query_truth_mapping_uploaded=False,
            files={n:wrapper.sha(payload/n) for n in ('rdkit_bootstrap.py','census_runner.py')})
        marker=payload/'r70_manifest.json';marker.write_text(json.dumps(manifest))
        wrapper.ROOT=working;wrapper.INPUT_ROOT=inputs;wrapper.PIN=wrapper.sha(marker)
        wrapper.main()
        cls.out=working/'r70_outputs';cls.result=json.loads((cls.out/'r70_complete.json').read_text())
        cls.receipt=json.loads((working/'r70_wrapper_complete.json').read_text())

    def test_actual_bootstrap_wrapper_and_cli(self):
        self.assertEqual(self.receipt['status'],'COMPLETE_VALIDATED_R70_CPU_CENSUS')
        self.assertEqual(self.receipt['historical_parent_records_verified'],235)
        self.assertFalse(self.receipt['models_loaded']);self.assertFalse(self.receipt['gpu_used'])
        self.assertEqual(self.receipt['hard_timeout_seconds'],2100)
        self.assertLessEqual(self.receipt['runner_budget_seconds'],1800)
        self.assertIn('Official-metric RDKit: 2026.03.3',(wrapper.ROOT/'r70_bootstrap.log').read_text())

    def test_incomplete_or_wrong_contract_rejected(self):
        for changes in ({'queries':39},{'historical_parent_records_verified':234},
                        {'models_loaded':True},{'status':'INCOMPLETE_PARENT_CENSUS'},
                        {'payload_manifest_sha256':'0'*64}):
            with self.subTest(changes=changes),self.assertRaises(AssertionError):
                wrapper.validate_complete(self.out,dict(self.result,**changes),wrapper.PIN)

    def test_modified_output_rejected(self):
        path=self.out/'r70_census.json';original=path.read_bytes()
        try:
            path.write_bytes(original+b'\n')
            with self.assertRaises(AssertionError):wrapper.validate_complete(self.out,self.result,wrapper.PIN)
        finally:path.write_bytes(original)

if __name__=='__main__':
    started=time.monotonic();r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Smoke))
    report=dict(status='PASS_MODEL_FREE_WRAPPER_SMOKE' if r.wasSuccessful() else 'FAIL',tests=r.testsRun,
        elapsed_seconds=time.monotonic()-started,kernel_template_sha256=wrapper.sha(EXP/'kernel_template.py'),
        official_rdkit_bootstrap_executed=True,census_runner='synthetic fixture; no data or model execution',
        scientific_runtime_validated=False,cpu_threads=1,gpu_used=False,labels_loaded=False,models_loaded=False)
    (HERE/'KERNEL_SMOKE.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if r.wasSuccessful() else 1)
