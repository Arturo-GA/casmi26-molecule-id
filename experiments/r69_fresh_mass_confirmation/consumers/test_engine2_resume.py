"""CPU-only exact-cache tests. Never opens a panel ledger or scores outcomes."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
from datetime import datetime, timezone
import contextlib, hashlib, importlib.util, json, shutil, sys, unittest, uuid
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, str(EXP / 'upload'))
sys.path.insert(0, str(ROOT))
import engine2_resume as loader


class LoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # tempfile's Windows chmod(0700) creates an inaccessible sandbox ACL.
        # A normal workspace directory inherits the existing project permissions.
        cls.base = ROOT / ('loader_fixture_' + uuid.uuid4().hex)
        cls.base.mkdir()
        cls.payload = cls.base / 'payload'
        cls.payload.mkdir()
        for path in (ROOT / 'cache').iterdir():
            shutil.copyfile(path, cls.payload / path.name)
        for name in ('public_0480.ipynb', 'queries.parquet', 'sample.csv', 'reference_mask.json',
                     'reference_identity_lookup.parquet', 'engine2_mask.py', 'component_mask.py', 'metric_key.py', 'legacy_mask.py'):
            shutil.copyfile(EXP / 'upload' / name, cls.payload / name)
        shutil.copyfile(ROOT / 'engine2_resume.py', cls.payload / 'engine2_resume.py')
        manifest = dict(experiment='R69_FRESH_MASS_CONFIRMATION', n_queries=40, n_spectra=137,
            private=True, submission=False, arms=['baseline_observer', 'mass_delta_only'], labels_for_scoring_uploaded=False,
            files={p.name: loader.sha(p) for p in cls.payload.iterdir() if p.is_file()})
        (cls.payload / 'launch_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        cls.comp = cls.base / 'COMP'
        cls.comp.mkdir()
        shutil.copyfile(cls.payload / 'queries.parquet', cls.comp / 'test.parquet')
        shutil.copyfile(cls.payload / 'sample.csv', cls.comp / 'sample_submission.csv')

    @classmethod
    def tearDownClass(cls):
        resolved = cls.base.resolve()
        assert resolved.parent == ROOT.resolve() and resolved.name.startswith('loader_fixture_')
        shutil.rmtree(resolved)

    def scope(self):
        return dict(COMP=str(self.comp), _R68_EXECUTED_CELLS=[dict(cell=32,
            original_sha256=loader.ORIGINAL_CELL32_SHA256,
            executed_sha256=loader.text_sha(loader.replacement_cell(loader.original_cell(self.payload))))])

    @contextlib.contextmanager
    def mutated(self, name, callback):
        path = self.payload / name
        original = path.read_bytes()
        try:
            path.write_bytes(callback(original))
            yield
        finally:
            path.write_bytes(original)

    def test_01_real_seal_schema(self):
        value = loader.validate_cache(self.payload)
        self.assertEqual(set(value), {'freeze', 'origin', 'lists', 'mask', 'loader_sha256', 'original_cell_sha256', 'computation_cell_sha256'})
        self.assertEqual(len(value['lists']), 40)
        self.assertEqual(sum(len(r['keys']) for r in value['lists'].values()), 1387)
        self.assertFalse(value['freeze']['cross_run_equality_tested'])
        self.assertNotIn('arms', value['freeze'])
        self.assertEqual(value['origin']['official_metric_differs_from_engine2_key'], 6)
        self.assertEqual(loader.replacement_cell(loader.original_cell(self.payload)), loader.make_resume_cell32(loader.original_cell(self.payload)))
        self.assertIs(loader.load_and_record, loader.resume_engine2)

    def test_02_order_and_input_tampering_rejected(self):
        def reverse_arrays(raw):
            data = json.loads(raw)
            first = next(iter(data.values()))
            first['smiles'].reverse(); first['keys'].reverse()
            return json.dumps(data).encode()
        for name, transform in [
            ('engine2_cached_lists.json', reverse_arrays),
            ('reference_mask.json', lambda raw: raw + b'\n'),
            ('sample.csv', lambda raw: raw + b'\n'),
            ('queries.parquet', lambda raw: raw + b'X'),
            ('engine2_cached_assets.json', lambda raw: raw + b'\n'),
            ('engine2_origin_producer.py', lambda raw: raw + b'\n'),
        ]:
            with self.subTest(artifact=name), self.mutated(name, transform), self.assertRaises(AssertionError):
                loader.validate_cache(self.payload)

    def test_03_false_origin_refit_cell_and_missing_record_rejected(self):
        def changed(raw, change):
            value = json.loads(raw); change(value)
            return json.dumps(value).encode()
        tests = [
            ('engine2_origin_complete.json', lambda v: v.update(public_ranker_refit_executed=False)),
            ('engine2_origin_launch.json', lambda v: v.update(version=2)),
            ('engine2_cached_cells.json', lambda v: v[-1].update(executed_sha256=loader.ORIGINAL_CELL32_SHA256)),
            ('engine2_cached_mask.json', lambda v: v['record_checks'].pop()),
            ('engine2_cached_mask.json', lambda v: v['record_checks'][0].update(neural_logits_available=False)),
            ('engine2_cache_freeze.json', lambda v: v.update(cross_run_equality_tested=True)),
        ]
        for name, transform in tests:
            with self.subTest(artifact=name), self.mutated(name, lambda raw: changed(raw, transform)), self.assertRaises(AssertionError):
                loader.validate_cache(self.payload)

    def test_04_actual_runtime_both_arms_identical_single_origin(self):
        from component_mask import RetrievalMask
        mask = RetrievalMask(self.payload)
        receipts = []
        # Reusing the real guard memoizes its identity checks across this test only.
        with patch('component_mask.RetrievalMask', return_value=mask):
            for arm in ('baseline_observer', 'mass_delta_only'):
                scope = self.scope(); out = self.base / arm
                with patch.dict(os.environ, {'R68_ARM': arm}):
                    receipt = loader.resume_engine2(scope, payload=self.payload, root=out)
                self.assertEqual(receipt['execution_mode'], 'REUSED_SEALED_R69_SINGLE_ORIGIN')
                self.assertFalse(receipt['computation_executed_this_run'])
                self.assertFalse(receipt['original_public_ranker_refit_executed_this_run'])
                self.assertTrue(receipt['producer_public_ranker_refit_executed'])
                self.assertFalse(receipt['cross_run_equality_tested'])
                self.assertNotIn('origin_arm', receipt)
                self.assertEqual(receipt['candidate_count'], 1387)
                self.assertEqual(receipt['original_engine2_key_metric_differences'], 6)
                self.assertEqual(loader.read(out / 'eng_lists.json'), scope['ENG'])
                for original, flat in loader.CACHE_FILES.items():
                    self.assertEqual(loader.sha(out / 'engine2_reused' / original), loader.sha(self.payload / flat))
                self.assertEqual(loader.sha(out / 'engine2_reused/engine2_cache_freeze.json'), loader.FREEZE_SHA256)
                receipts.append(receipt)
        self.assertEqual(loader.sha(self.base / 'baseline_observer/eng_lists.json'), loader.sha(self.base / 'mass_delta_only/eng_lists.json'))
        self.assertEqual(receipts[0]['computation_payload_manifest_sha256'], receipts[1]['computation_payload_manifest_sha256'])
        with patch.dict(os.environ, {'R68_ARM': 'baseline_observer'}), patch('component_mask.RetrievalMask', return_value=mask), self.assertRaises(AssertionError):
            loader.resume_engine2(self.scope(), payload=self.payload, root=self.base / 'baseline_observer')

    def test_05_stale_scope_and_loader_receipt_rejected(self):
        with patch.dict(os.environ, {'R68_ARM': 'baseline_observer'}):
            scope = self.scope(); scope['ENG'] = {}
            with self.assertRaises(AssertionError):
                loader.resume_engine2(scope, payload=self.payload, root=self.base / 'refused_eng')
            scope = self.scope(); scope['_R68_EXECUTED_CELLS'][0]['executed_sha256'] = loader.COMPUTATION_CELL32_SHA256
            with self.assertRaises(AssertionError):
                loader.resume_engine2(scope, payload=self.payload, root=self.base / 'refused_source')
            self.assertFalse((self.base / 'refused_eng').exists())
            self.assertFalse((self.base / 'refused_source').exists())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(LoaderTests))
    report = dict(utc=datetime.now(timezone.utc).isoformat(), status='PASS' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun, errors=len(result.errors), failures=len(result.failures),
        cache_freeze_sha256=loader.FREEZE_SHA256, loader_sha256=loader.sha(ROOT / 'engine2_resume.py'),
        test_sha256=loader.sha(Path(__file__)), actual_cache_queries=40, actual_cached_candidates=1387,
        producer_origin_count=1, actual_runtime_loader_both_arms_tested=result.wasSuccessful(), scores_recomputed=False,
        query_spectra_arrays_read=False, answers_opened=False, GPU=False, network=False)
    (ROOT / 'ENGINE2_RESUME_TESTS.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)
