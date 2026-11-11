"""CPU-only software contracts on known fixtures, never a prediction benchmark."""
from __future__ import annotations

import os
import sys
sys.dont_write_bytecode = True
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NUMBA_DISABLE_JIT"] = "1"

import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

import numpy as np
from rdkit import rdBase
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "research/r67_class3_generation_audit/public_source"
CP = SOURCE / "casmi26-v3-models/code/casmi/chem.py"
DP = SOURCE / "casmi26-v3-models/code/casmi/derive.py"
FP = SOURCE / "casmi26-v3-models/code/casmi/frag.py"
HP = SOURCE / "casmi26-v4b-models/code/fe_v4/hooks_v1.py"


def load_source(path, namespace, skip_module=None):
    """Replace package imports only; keep original function AST/line numbers."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and (n.level or n.module == skip_module))]
    namespace.setdefault("__name__", "r67b_fixture_" + path.stem)
    exec(compile(tree, str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def load_patch():
    spec = importlib.util.spec_from_file_location("r67b_generation_patch", HERE / "generation_patch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PATCH = load_patch()
CHEM = load_source(CP, {})
DERIVE = load_source(DP, {"chem": CHEM})
FRAG = load_source(FP, {"chem": CHEM})


def hooks_for_engine(parents):
    # Genuine standardization, metric key, fingerprint and graph fragments.
    hooks = load_source(HP, {"chem": CHEM, "derive": DERIVE, "fragmod": FRAG}, "casmi")
    fps = np.stack([CHEM.raw_fingerprint(p) for p in parents])
    engine = SimpleNamespace(
        cfg=SimpleNamespace(gen_max_per_parent=60, gen_max_total=150, gen_n_analog=6,
                            gen_min_sim=.3, gen_tol_da=.004, ppm_win=10.),
        L=SimpleNamespace(struct_smiles=parents, struct_mass=np.array([CHEM.mol_props(p)[1] for p in parents])),
        train_fp=np.packbits(fps, axis=1), pool=SimpleNamespace(nbits=fps.shape[1], bits=np.arange(fps.shape[1])),
        analogs=lambda *a, **k: [], _last_gen=[], _derlog=[])
    hooks.install(engine)
    hooks.reset(engine)
    return engine, hooks


def comparable(value):
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [comparable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_case(parents, target, mode=None, exclude_keys=()):
    engine, hooks = hooks_for_engine(parents)
    original = engine.generate
    analogs = [(i, .9 - i * .03, 0., False) for i in range(len(parents))]
    mass = CHEM.mol_props(target)[1]
    if mode is None:
        result = engine.generate(analogs, mass, set(exclude_keys))
        return comparable(result), comparable(engine._derlog), None
    with PATCH.GenerationPatch(engine, hooks, mode) as patch:
        patch.query_id = "known-software-fixture"
        result = engine.generate(analogs, mass, set(exclude_keys))
        audit = patch.last_audit
        assert audit["audit_complete"], audit["observer_errors"]
    assert engine.generate is original
    return comparable(result), comparable(engine._derlog), audit


SUMMARY = {"parity_cases": [], "isolated_repairs": {}, "budget_contracts": {}}


class GenerationContracts(unittest.TestCase):
    def test_01_exact_baseline_parity_and_metadata(self):
        fixtures = [
            (["Oc1ccccc1"], "COc1ccccc1"),
            (["Cc1ccccc1"], "O=C(O)c1ccccc1"),
            (["CC(=O)Oc1ccccc1"], "COc1ccccc1"),
            (["Oc1ccccc1"], "Oc1ccc(O)cc1"),
            (["COc1ccccc1"], "Oc1ccccc1"),
            (["Nc1ccccc1"], "CNc1ccccc1"),
            (["CCO"], "CCOC"),
            (["CC=CC"], "CCCC"),
            (["CC(O)CC"], "CCC(C)=O"),
            (["CCOC"], "CCO"),
            (["Oc1ccccc1", "Oc1ccccc1"], "COc1ccccc1"),
            (["Oc1ccccc1", "Cc1ccccc1", "COc1ccccc1"], "Oc1ccc(O)cc1"),
            (["CCO"], "Oc1ccccc1"),
        ]
        for parents, target in fixtures:
            with self.subTest(parents=parents, target=target):
                expected, expected_log, _ = run_case(parents, target)
                observed, observed_log, audit = run_case(parents, target, "baseline_observer")
                self.assertEqual(expected, observed)  # includes FP and graph-fragment byte hashes
                self.assertEqual(expected_log, observed_log)
                self.assertEqual(audit["counts"].get("accepted", 0), len(observed))
                self.assertEqual(len(audit["products"]), audit["counts"].get("products_filter_entered", 0))
                self.assertTrue(all(x["status"] != "processing" for x in audit["products"]))
                self.assertTrue(all(x["steps"] == 1 for x in observed))
                self.assertLessEqual(len(observed), 150)
                for p in audit["parents"]:
                    self.assertLessEqual(p["raw_returned"], 60)
                    self.assertLessEqual(p["reaction_applications"], 800)
                    self.assertEqual(p["reaction_applications"], 800 - p["budget_remaining"])
                SUMMARY["parity_cases"].append({"parents": parents, "target": target,
                                                 "products": len(observed), "counts": audit["counts"]})

    def test_02_mass_and_order_repairs_are_separate(self):
        fixtures = {
            "mass": (["Cc1ccccc1"], "O=C(O)c1ccccc1"),
            "order": (["CC(=O)Oc1ccccc1"], "COc1ccccc1"),
        }
        for label, (parents, target) in fixtures.items():
            target_key = CHEM.score_key(target)
            rows = {}
            for mode in PATCH.MODES:
                result, _, audit = run_case(parents, target, mode)
                rows[mode] = {"target_generated": any(x["key"] == target_key for x in result),
                              "products": len(result), "counts": audit["counts"],
                              "origins": sorted(set(x["origin"] for x in audit["products"]))}
                self.assertTrue(all(x["steps"] == 1 for x in result))
            self.assertFalse(rows["baseline_observer"]["target_generated"])
            correct = "mass_delta_only" if label == "mass" else "reverse_order_only"
            other = "reverse_order_only" if label == "mass" else "mass_delta_only"
            self.assertTrue(rows[correct]["target_generated"])
            self.assertFalse(rows[other]["target_generated"])
            SUMMARY["isolated_repairs"][label] = rows

    def test_03_pool_and_generated_duplicate_rejections(self):
        parents, target = ["Oc1ccccc1", "Oc1ccccc1"], "COc1ccccc1"
        expected, log, _ = run_case(parents, target, exclude_keys=[CHEM.score_key(target)])
        observed, observed_log, audit = run_case(parents, target, "baseline_observer", [CHEM.score_key(target)])
        self.assertEqual(expected, observed)
        self.assertEqual(log, observed_log)
        self.assertGreater(audit["counts"].get("rejected_duplicate_pool", 0), 0)
        _, _, second = run_case(parents, target, "baseline_observer")
        self.assertGreater(second["counts"].get("rejected_duplicate_generated", 0), 0)

    def test_04_no_global_table_mutation_and_context_restoration(self):
        DERIVE.matching_transforms(0.)  # warm the original cache once
        namespace = DERIVE.matching_transforms.__globals__
        tables_before = deepcopy(namespace["_TRANSFORMS"])
        combos_before = deepcopy(namespace["_COMBOS"])
        combos_object = namespace["_COMBOS"]
        e, h = hooks_for_engine(["Oc1ccccc1"])
        original, rec = e.generate, h.derive_rec
        for mode in PATCH.MODES:
            with self.assertRaisesRegex(RuntimeError, "synthetic exception"):
                with PATCH.GenerationPatch(e, h, mode):
                    raise RuntimeError("synthetic exception")
            self.assertIs(e.generate, original)
            self.assertIs(h.derive_rec, rec)
            self.assertEqual(namespace["_TRANSFORMS"], tables_before)
            self.assertEqual(namespace["_COMBOS"], combos_before)
            self.assertIs(namespace["_COMBOS"], combos_object)
        self.assertIsNone(sys.gettrace())

    def test_05_matching_lists_preserve_original_prefix_and_mass_isolation(self):
        e, h = hooks_for_engine(["Oc1ccccc1"])
        baseline = PATCH.GenerationPatch(e, h, "baseline_observer")
        reverse = PATCH.GenerationPatch(e, h, "reverse_order_only")
        mass = PATCH.GenerationPatch(e, h, "mass_delta_only")
        self.assertEqual(reverse.view.pairs[:len(baseline.view.pairs)], baseline.view.pairs)
        hydrogen = CHEM.MASS["H"]
        for (c, value), (c2, changed) in zip(baseline.view.pairs, mass.view.pairs):
            self.assertEqual(c, c2)
            self.assertAlmostEqual(changed, value - c.count("carboxyl_CH3") * 2 * hydrogen)
            if "carboxyl_CH3" not in c:
                self.assertEqual(value, changed)
        self.assertIs(baseline.call_generate, baseline.original_generate)
        self.assertIs(reverse.call_generate.__code__, baseline.original_generate.__code__)
        self.assertIs(mass.call_generate.__code__, baseline.original_generate.__code__)
        self.assertEqual(len(baseline.view.pairs), 1127)
        self.assertEqual(len(reverse.view.pairs), 2162)
        SUMMARY["budget_contracts"].update(original_combo_count=len(baseline.view.pairs),
                                             reverse_combo_count=len(reverse.view.pairs),
                                             generator_code_object_unchanged=True,
                                             cfg_parent_limit=60, cfg_total_limit=150, derive_reaction_budget=800)

    def test_06_audit_round_trip_and_budget_guard(self):
        e, h = hooks_for_engine(["Oc1ccccc1"])
        with PATCH.GenerationPatch(e, h) as patch:
            patch.query_id = "unit-opaque-1"
            e.generate([(0, .9, 0., False)], CHEM.mol_props("COc1ccccc1")[1], set())
            path = HERE / "checks" / "BASELINE_EXAMPLE_AUDIT.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            patch.write_last_audit(path)
            patch.query_id = "no-generation-query"
            self.assertIsNone(patch.last_audit)
            with self.assertRaisesRegex(RuntimeError, "No generation"):
                patch.write_last_audit(path)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["query_id"], "unit-opaque-1")
        e.cfg.gen_max_total = 151
        with self.assertRaisesRegex(ValueError, "budgets"):
            PATCH.GenerationPatch(e, h)

    def test_07_unchanged_code_really_stops_at_800_60_and_150(self):
        # Explicit synthetic helper stubs ONLY for hitting boundary branches.
        # The generation/derive function code objects themselves are original.
        e, h = hooks_for_engine(["Oc1ccccc1"])
        applications = []
        noop = SimpleNamespace(
            matching_transforms=lambda *a: [("noop",)] * 1000,
            apply_transform=lambda mol, name, **kw: applications.append(1) or [mol])
        fn = PATCH._clone(h.derive_rec, {"derive": noop, "_COMBO": {}})
        out = fn("Oc1ccccc1", 1., max_per_analog=60)
        self.assertEqual(out, [])
        self.assertEqual(len(applications), 800)

        serial = [0]
        def abundant(mol, name, max_products):
            if name == "first":
                return [Chem.MolFromSmiles("C")] * max_products
            items = []
            for _ in range(max_products):
                serial[0] += 1
                items.append(Chem.MolFromSmiles("C" * serial[0]))
            return items
        many = SimpleNamespace(matching_transforms=lambda *a: [("first", "second")], apply_transform=abundant)
        fn = PATCH._clone(h.derive_rec, {"derive": many, "_COMBO": {}})
        out = fn("Oc1ccccc1", 1., max_per_analog=60)
        self.assertEqual(len(out), 60)
        self.assertEqual(serial[0], 24 * 16)

        e.L.struct_smiles = [f"synthetic_parent_{i}" for i in range(6)]
        e.L.struct_mass = np.ones(6)
        e.train_fp = np.zeros((6, 1), np.uint8)
        e.pool = SimpleNamespace(nbits=1, bits=np.array([0]))
        synthetic_chem = SimpleNamespace(
            standardize_smiles=lambda s: s, score_key=lambda s: s,
            mol_props=lambda s: ("synthetic", 100., 1), raw_fingerprint=lambda s: np.array([1.]))
        def sixty(parent, delta, **kwargs):
            return [parent + "_product_" + str(i) for i in range(60)]
        fn = PATCH._clone(e.generate, {"derive_rec": sixty, "chem": synthetic_chem,
                                      "fragmod": SimpleNamespace(fragments_for_smiles=lambda s: np.array([1.])),
                                      "_COMBO": {}})
        result = fn([(i, .9, 0., False) for i in range(6)], 100., set())
        self.assertEqual(len(result), 150)
        self.assertEqual([sum(x["parent"] == i for x in result) for i in range(6)], [60, 60, 30, 0, 0, 0])
        SUMMARY["budget_contracts"].update(boundary_stress_helpers="explicit synthetic stubs, no chemical claims",
                                             observed_reaction_stop=800, observed_raw_output_stop=60,
                                             observed_total_acceptance_stop=150)


if __name__ == "__main__":
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GenerationContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    SUMMARY.update(status="PASS" if result.wasSuccessful() else "FAIL", tests_run=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors), rdkit=rdBase.rdkitVersion,
                   seconds=time.perf_counter() - started, cpu_threads=1, gpu=False,
                   real_standardization_fingerprints_and_fragments=True,
                   scientific_claim="SOFTWARE_CONTRACT_ONLY_NOT_BLIND_ACCURACY",
                   limitations=["No candidate retrieval, model features/ranker, fusion or top25 evaluated.",
                                "Known synthetic targets, not validation molecules or leaderboard evidence."])
    (HERE / "checks").mkdir(exist_ok=True)
    (HERE / "checks" / "TEST_RESULTS.json").write_text(json.dumps(SUMMARY, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
