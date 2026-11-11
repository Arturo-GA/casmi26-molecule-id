"""CPU1 known software fixtures; no panel, answers, GPU or network."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',NUMBA_DISABLE_JIT='1')
from pathlib import Path
import importlib.util,json,unittest,time
from copy import deepcopy

HERE=Path(__file__).resolve().parent
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
fixture=module(HERE.parent/'r67b_generation_repairs/test_generation_patch.py','r67c_software_fixture')
selector=module(HERE/'parent_selection.py','r67c_parent_selection')
G=fixture.PATCH.GenerationPatch;S=selector.MassFeasibleParents

class Contracts(unittest.TestCase):
    def test_control_calls_exact_original_and_retains_full_analog_channel(self):
        parents=['Oc1ccccc1','CCO','Cc1ccccc1','Nc1ccccc1','CC(=O)Oc1ccccc1','COc1ccccc1','Oc1ccccc1']
        e,h=fixture.hooks_for_engine(parents);analogs=[(i,.95-i*.03,0.,False) for i in range(len(parents))]
        e._last_an=analogs;target=fixture.CHEM.mol_props('COc1ccccc1')[1]
        original=e.generate;expected=fixture.comparable(original(analogs,target,set()));h.reset(e);e._last_an=analogs
        with G(e,h) as g:
            with S(e,h.derive,'original_top6') as s:
                g.query_id=s.query_id='synthetic-control'
                actual=fixture.comparable(e.generate(analogs,target,set()))
                self.assertEqual(actual,expected);self.assertTrue(s.last_audit['audit_complete'])
                self.assertEqual(s.last_audit['selected_sids'],list(range(6)))
                self.assertIs(e._last_an,analogs)
                self.assertEqual(len(s.last_audit['parents']),7)
        self.assertIs(e.generate,original)

    def test_mass_gate_uses_later_feasible_parent_without_mass_repair(self):
        # Six very light references have no matching delta; phenol at rank7 does.
        parents=['[He]']*6+['Oc1ccccc1','Cc1ccccc1']
        e,h=fixture.hooks_for_engine(parents);analogs=[(i,.9-i*.02,0.,False) for i in range(8)]
        e._last_an=analogs;before=list(analogs)
        target=fixture.CHEM.mol_props('COc1ccccc1')[1]
        with G(e,h) as g:
            with S(e,h.derive) as s:
                g.query_id=s.query_id='synthetic-mass-gate'
                result=e.generate(analogs,target,set())
                audit=s.last_audit
                self.assertEqual(audit['original_selected_sids'],list(range(6)))
                self.assertIn(6,audit['selected_sids'])
                self.assertTrue(all(r['matching_combo_count']>0 for r in audit['parents'] if r['selected']))
                self.assertLessEqual(audit['selected_count'],6)
                self.assertTrue(any(x['key']==fixture.CHEM.score_key('COc1ccccc1') for x in result))
                self.assertEqual(analogs,before);self.assertIs(e._last_an,analogs)
                self.assertEqual(h.derive._TRANSFORMS['carboxyl_CH3'][1],{'O':2})
                self.assertTrue(g.last_audit['audit_complete'])
                out=HERE/'checks';out.mkdir(exist_ok=True);s.write_last_audit(out/'SEED_EXAMPLE.json')

    def test_threshold_empty_selection_and_exception_restore(self):
        e,h=fixture.hooks_for_engine(['Oc1ccccc1']);original=e.generate
        target=fixture.CHEM.mol_props('COc1ccccc1')[1]
        analogs=[(0,.299,0.,False)];e._last_an=analogs
        with self.assertRaisesRegex(RuntimeError,'controlled'):
            with G(e,h) as g:
                with S(e,h.derive) as s:
                    self.assertEqual(e.generate(analogs,target,set()),[])
                    self.assertEqual(s.last_audit['selected_count'],0)
                    self.assertTrue(s.last_audit['audit_complete'])
                    s.query_id='next-with-no-generation';self.assertIsNone(s.last_audit)
                    raise RuntimeError('controlled')
        self.assertIs(e.generate,original)

    def test_forbids_combined_treatment_and_budget_changes(self):
        e,h=fixture.hooks_for_engine(['Oc1ccccc1'])
        with G(e,h,'mass_delta_only'):
            with self.assertRaisesRegex(ValueError,'baseline_observer'):S(e,h.derive)
        with G(e,h):
            e.cfg.gen_n_analog=7
            with self.assertRaisesRegex(ValueError,'budgets'):S(e,h.derive)

if __name__=='__main__':
    started=time.monotonic();r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    out=HERE/'checks';out.mkdir(exist_ok=True)
    (out/'TEST_RESULTS.json').write_text(json.dumps(dict(status='PASS' if r.wasSuccessful() else 'FAIL',tests=r.testsRun,
      seconds=time.monotonic()-started,cpu_threads=1,gpu=False,answers_read=False,
      scope='SOFTWARE_CONTRACTS_NOT_BLIND_ACCURACY'),indent=2)+'\n')
    raise SystemExit(0 if r.wasSuccessful() else 1)
