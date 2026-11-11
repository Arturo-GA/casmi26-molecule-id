"""CPU1 source/runtime fixtures. No real panel, model, training, GPU or answers."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import ast
import hashlib
import json
import subprocess
import sys
import time
import types
import unittest
from unittest import mock
import uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from producer_preflight import extract,prepare_cells,emitted_sources,check,CELLS
from engine2_producer import execute_cells,validate_inputs,bind_assets
SOURCE=ROOT/'experiments/r61_full_base_bridge96/upload'

class ProducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen=extract(SOURCE);cls.cells=prepare_cells(cls.frozen)
        cls.directory=HERE/'checks'/('producer_fixture_'+uuid.uuid4().hex);cls.directory.mkdir(parents=True)

    def test_source_and_emitted_parity(self):
        self.assertEqual(CELLS,(2,5,26,28,30,32))
        files=emitted_sources(self.cells[32]['code'])
        # Same four computation files as audited R68v2; only outer validation differs.
        from engine2_mask import patch_engine_cell
        original=''.join(self.frozen['cells'][32]['source'])
        self.assertEqual(files,emitted_sources(patch_engine_cell(original)))
        self.assertNotIn('engine2_resume',self.cells[32]['code'])
        self.assertNotIn('assert ENG,',self.cells[32]['code'])
        self.assertIn('rr.returncode==0',self.cells[32]['code'])
        mutated=json.loads(json.dumps(self.frozen))
        text=''.join(mutated['cells'][32]['source'])
        self.assertTrue('ppm / 1e6' in text)
        mutated['cells'][32]['source']=[text.replace('ppm / 1e6','(ppm+1) / 1e6',1)]
        with self.assertRaises(ValueError):prepare_cells(mutated)

    def _run_fixture(self,empty=False,bad=False,smoke=False):
        import pandas as pd
        directory=self.directory/uuid.uuid4().hex;directory.mkdir();comp=directory/'comp';comp.mkdir()
        ids=[f'FIXTURE_{i:03}' for i in range(40)]
        query=pd.DataFrame(dict(molecule_id=ids,spectrum_id=['S'+x for x in ids]))
        query.to_parquet(comp/'test.parquet',index=False)
        pd.DataFrame(dict(molecule_id=ids,smiles=['CC']*40)).to_csv(comp/'sample_submission.csv',index=False)
        oldenv=dict(os.environ);os.environ['R69_COMP']=str(comp)
        receipt=directory/'r68_engine2_mask.json'
        captured=[]
        def run(args,**kwargs):
            captured.append((args,kwargs))
            self.assertEqual(list(map(Path,args[2:])),[comp/'test.parquet',comp/'train.parquet',comp/'sample_submission.csv',directory/'eng_lists.json'])
            self.assertEqual(kwargs['env']['PYTHONHASHSEED'],'0')
            self.assertEqual(kwargs['timeout'],4*3600)
            records=[dict(query_id=q,candidates=(0 if empty or i==0 else 1),remaining_forbidden=0,
                         neutral_mass_valid=True,target_mass=100.+i,neural_logits_available=True) for i,q in enumerate(ids)]
            if bad:records.pop()
            obj={r['query_id']:dict(smiles=['CC'],keys=['K']) for r in records if r['candidates']}
            (directory/'eng_lists.json').write_text(json.dumps(obj))
            receipt.write_text(json.dumps(dict(status='PASS_ENGINE2_RETRIEVAL_MASK',record_checks=records)))
            return types.SimpleNamespace(returncode=0,stdout='+ PubChemLite CC0 3 new structures',stderr='')
        scope={'__name__':'fixture'}
        ran=[]
        def executor(code,namespace):
            number=int(code.co_filename.rsplit('_',1)[1]);ran.append(number)
            if number in (2,5):return # dependency bootstrap is source-compiled, not numerically executed
            if number==26:
                namespace.update(os=os,sys=sys,time=time,json=json,subprocess=types.SimpleNamespace(run=run,check_output=lambda *a,**k:'Fixture T4'),ICE_BUDGET=5400)
                return
            if number==32:
                # Only absolute output routing is changed for this isolated fixture.
                redirected=self.cells[32]['code'].replace('/kaggle/working',directory.as_posix())
                exec(compile(redirected,code.co_filename,'exec'),namespace)
                return
            exec(code,namespace)
            if number==30 and smoke:namespace['IS_RERUN']=False
        try:
            with mock.patch('subprocess.check_output',return_value='Fixture T4'):
                ledger=execute_cells(self.cells,scope,directory,executor=executor)
            self.assertEqual(ran,list(CELLS));self.assertEqual(len(captured),1)
            self.assertEqual(ledger,check(SOURCE)['cells'])
            self.assertEqual(scope['_R69_ENGINE2_COVERAGE']['queries'],40)
            self.assertEqual(len(scope['ENG']),0 if empty else 39)
            self.assertNotIn('PC',scope);self.assertNotIn('E',scope)
            files=emitted_sources(self.cells[32]['code'])
            for name,value in files.items():
                expected=value.replace('/kaggle/working',directory.as_posix())
                self.assertEqual((directory/'eng'/name).read_text(),expected)
        finally:os.environ.clear();os.environ.update(oldenv)

    def test_real_cell32_and_control_flow(self):self._run_fixture()
    def test_all_audited_empty_is_not_failure(self):self._run_fixture(empty=True)
    def test_missing_query_record_fails(self):
        with self.assertRaisesRegex(AssertionError,'records missing/duplicated'):self._run_fixture(bad=True)
    def test_smoke_switch_fails_before_engine(self):
        with self.assertRaisesRegex(AssertionError,'Refuse smoke/truncated'):self._run_fixture(smoke=True)

    def test_real_input_schema_and_peak_shapes(self):
        import pandas as pd
        directory=self.directory/uuid.uuid4().hex;directory.mkdir()
        ids=[f'FIXTURE_{i:03}' for i in range(40)]
        frame=pd.DataFrame(dict(molecule_id=ids,spectrum_id=['S'+x for x in ids],
            ms2_mzs=[[40.,80.]]*40,ms2_normalized_intensities=[[1.,.2]]*40,precursor_mz=[150.]*40,
            adduct=['[M+H]+']*40,ionization_mode=['positive']*40,collision_energy_ev=[20.]*40,instrument_type=['timsTOF']*40))
        pd.DataFrame(dict(molecule_id=ids,smiles=['CC']*40)).to_csv(directory/'sample.csv',index=False)
        frame.to_parquet(directory/'queries.parquet',index=False)
        self.assertEqual(len(validate_inputs(directory,SOURCE)[0]),40)
        frame['adduct']='[UNKNOWN]'
        frame.to_parquet(directory/'queries.parquet',index=False)
        with self.assertRaisesRegex(AssertionError,'No positive finite public neutral mass'):validate_inputs(directory,SOURCE)
        frame['adduct']='[M+H]+'
        frame.drop(columns=['adduct']).to_parquet(directory/'queries.parquet',index=False)
        with self.assertRaisesRegex(AssertionError,'Missing Engine2 input features'):validate_inputs(directory,SOURCE)
        frame.loc[0,'ms2_mzs']=[40.]
        frame.to_parquet(directory/'queries.parquet',index=False)
        with self.assertRaisesRegex(AssertionError,'Peak array shape mismatch'):validate_inputs(directory,SOURCE)

    def test_partial_historical_hashes_do_not_claim_full_roster(self):
        directory=self.directory/uuid.uuid4().hex;directory.mkdir()
        for folder,names in (
            ('coconut',('coco_fp.npy','coco_mass.npy','coco_meta.pkl','fp_bits.npy')),
            ('casmi-chebi-lmsd-structures',('bio_fp.npy','bio_mass.npy','bio_meta.pkl')),
            ('casmi26-pubchemlite-cc0-candidate-fingerprints',('pubchemlite_fp.npy','pubchemlite_mass.npy','pubchemlite_meta.pkl')),
            ('casmi26-fp-models-v2',('fp_single_s2.pt','fp_merged_m1.pt')),
            ('ranker',('rank_train.npz','sim_rank_rows_nofp.npz'))):
            target=directory/folder;target.mkdir()
            for name in names:(target/name).write_bytes(name.encode())
        train=directory/'train.parquet';train.write_bytes(b'synthetic-public-train')
        first=bind_assets(train,directory)
        keys=('train','ranker/rank_train.npz','ranker/sim_rank_rows_nofp.npz')
        partial={k:first['assets'][k]['sha256'] for k in keys}
        result=bind_assets(train,directory,historical_partial=partial)
        self.assertEqual(len(result['assets']),15)
        self.assertEqual(result['historical_partial_verified_keys'],sorted(keys))
        self.assertFalse(result['historical_full_roster_verified'])
        partial['train']='0'*64
        with self.assertRaisesRegex(AssertionError,'Historical Engine2 asset changed'):
            bind_assets(train,directory,historical_partial=partial)

if __name__=='__main__':
    # --source-only runs on Python3.13 without NumPy installed: import stub can
    # satisfy annotations/imports only; no numerical function is executed.
    if '--source-only' in sys.argv:
        try:import numpy
        except ImportError:sys.modules['numpy']=types.ModuleType('numpy')
        print(json.dumps(check(SOURCE),indent=2));raise SystemExit(0)
    started=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromTestCase(ProducerTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,
                seconds=time.monotonic()-started,source_cells=list(CELLS),
                real_outer_cell32_executed_with_model_subprocess_stub=True,
                setup_cells_2_5_26_stubbed=True,real_data_or_models_loaded=False,
                numerical_inference_validated=False,gpu_used=False,answer_ledger_loaded=False)
    (HERE/'checks'/'PRODUCER_CPU_TESTS.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
