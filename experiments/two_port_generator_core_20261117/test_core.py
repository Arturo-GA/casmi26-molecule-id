"""Only declared synthetic molecules; no datasets, dictionaries or test identities."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import time
CPU0 = time.process_time()
WALL0 = time.monotonic()
import copy
import ctypes
import hashlib
import inspect
import json
from pathlib import Path
import sys
import threading
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def guard():
    if time.process_time() - CPU0 >= 27:
        raise TimeoutError('Toy CPU30 cap approaching')


def expect_error(fn, exception):
    try:
        fn()
    except exception:
        return
    raise AssertionError('Expected contract failure was not raised')


def main():
    assert not (HERE / 'FREEZE.json').exists(), 'Do not overwrite an earlier toy run'
    sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
    import check_membership as limits
    assert sha(limits.__file__) == 'fd72c3a7982b1bc6bd30d62b75e19a3b014beF18121577d1800de831fab5c1f7'.lower()
    limits.MEMORY_LIMIT = 1024**3
    controls = limits.resource_limits()
    # TC01 is running on mask4; use mask2 if available.
    if controls['original_mask'] & 2:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 2)
        controls['logical_cpu'] = 1
    done = threading.Event()
    def monitor():
        while not done.wait(.05):
            if time.process_time() - CPU0 >= 29:
                os._exit(124)
    threading.Thread(target=monitor, daemon=True).start()
    import core
    freeze = {'before_synthetic_chemistry': True, 'code_sha256': sha(HERE / 'core.py'),
              'test_sha256': sha(__file__), 'protocol_sha256': sha(HERE / 'PROTOCOL.txt'),
              'helper_pins': core.PINS, 'controls': controls, 'pid': os.getpid(),
              'cpu_cap': 30, 'ram_cap': 1024**3, 'rdkit': core.rdBase.rdkitVersion,
              'real_datasets_or_rule_dictionaries_read': False, 'gpu_used': False}
    save(HERE / 'FREEZE.json', freeze)
    checks = {}
    tc = core.tc

    # Symmetric source variable, asymmetric core and target: both regioisomers.
    c = '[1*]c1ccc(F)cc1.[2*]c1ccccc1'
    va = '[1*]O[2*]'
    vb = '[1*]CO[2*]'
    anchor = tc.reconstruct(c, va)
    rule = core.canonical_rule(va, vb, 7)
    decompositions = [(c, va, 2)]
    before = copy.deepcopy((decompositions, [rule]))
    two = core.apply_rules(anchor, decompositions, [rule], guard=guard)
    assert len(two['products']) == 2 and two['paths_preserved'] == 2
    assert len({p['metric_key'] for p in two['products']}) == 2
    assert all(p['paths'][0]['frequency_train_pairs'] == 7 for p in two['products'])
    assert before == (decompositions, [rule])
    checks['symmetric_Va_asymmetric_core_and_Vb_keeps_two_products'] = True
    checks['inputs_not_mutated'] = True
    swapped = core.apply_rules(anchor, [(tc.swap_text(c), tc.swap_text(va), 2)], [rule], guard=guard)
    assert swapped == two
    duplicate = core.apply_rules(anchor, decompositions * 2, [rule, copy.deepcopy(rule)], guard=guard)
    assert duplicate == two
    checks['global_port_gauge_and_duplicate_records_invariant'] = True

    # With a symmetric core the two alignments give one structure but two paths.
    cs = '[1*]c1ccccc1.[2*]c1ccccc1'
    symmetric = core.apply_rules(tc.reconstruct(cs, va), [(cs, va)], [rule], guard=guard)
    assert len(symmetric['products']) == 1 and symmetric['paths_preserved'] == 2
    checks['identical_product_merges_without_dropping_distinct_paths'] = True

    # Real tautomer equivalence, not a fabricated same-key fixture.
    keto = core.canonical_rule(va, '[1*]C(=O)C[2*]', 3)
    enol = core.canonical_rule(va, '[1*]C(O)=C[2*]', 5)
    taut = core.apply_rules(tc.reconstruct(cs, va), [(cs, va)], [keto, enol], guard=guard)
    assert len(taut['products']) == 1
    assert len(taut['products'][0]['aliases']) == 2 and taut['paths_preserved'] == 4
    assert {p['frequency_train_pairs'] for p in taut['products'][0]['paths']} == {3, 5}
    checks['true_keto_enol_aliases_dedup_by_metric_all_paths_retained'] = True
    keto_var, enol_var = '[1*]C(=O)C[2*]', '[1*]C(O)=C[2*]'
    alias_only = core.apply_rules(tc.reconstruct(cs, keto_var), [(cs, keto_var)],
                                 [core.canonical_rule(keto_var, enol_var)], guard=guard)
    assert not alias_only['products'] and alias_only['counts']['UNCHANGED_METRIC_IDENTITY'] > 0
    checks['tautomer_only_edit_not_mistaken_for_new_identity'] = True

    # Use measured-style synthetic precursor observations, never a gold formula API.
    _, composition, neutral_mass = core.mass.neutral_inventory(two['products'][0]['smiles'])
    observations = [{'adduct': a, 'precursor_mz': core.mass.ion_mz(composition, a)} for a in core.mass.ADDUCTS]
    checked, recovered = core.mass.mass_context(observations)
    assert len(checked) == 7 and abs(neutral_mass - recovered) < 1e-9
    mass_ok = core.apply_rules(anchor, decompositions, [rule], observations=observations, guard=guard)
    assert len(mass_ok['products']) == 2 and all(p['max_normalized_mass_error'] < 1e-9 for r in mass_ok['products'] for p in r['paths'])
    single_bad = [{'adduct': '[M+H]+', 'precursor_mz': observations[0]['precursor_mz'] + 1}]
    bad = core.apply_rules(anchor, decompositions, [rule], observations=single_bad, guard=guard)
    assert not bad['products'] and bad['counts']['MASS_INCOMPATIBLE'] == 2
    conflict = copy.deepcopy(observations)
    conflict[1]['precursor_mz'] += 1
    assert core.apply_rules(anchor, decompositions, [rule], observations=conflict)['abstention'] == 'INCONSISTENT_NEUTRAL_MASS'
    assert core.apply_rules(anchor, decompositions, [rule], observations=[{'adduct': '[M+2H]2+', 'precursor_mz': 100}])['abstention'] == 'UNKNOWN_ADDUCT'
    checks['seven_adduct_masses_and_conflict_abstentions'] = True

    expect_error(lambda: core.apply_rules(anchor, [('[1*]c1ccccc1.[1*]c1ccccc1', va)], [rule]), core.InputContractError)
    expect_error(lambda: core.apply_rules(anchor, [(cs, va)], [rule]), core.InputContractError)
    incompatible = core.canonical_rule('[1*]N[2*]', vb)
    assert core.apply_rules(anchor, decompositions, [incompatible])['attempts'] == 0
    conflicting_rule = copy.deepcopy(rule)
    conflicting_rule['frequency_train_pairs'] += 1
    expect_error(lambda: core.apply_rules(anchor, decompositions, [rule, conflicting_rule]), core.InputContractError)
    expect_error(lambda: core.apply_rules(anchor, decompositions, [rule], target_smiles='CC'), TypeError)
    expect_error(lambda: core.apply_rules(anchor, decompositions, [rule], gold_formula='C2H6'), TypeError)
    expect_error(lambda: core.apply_rules(anchor, decompositions, [rule], observations=[{'adduct': '[M+H]+', 'precursor_mz': 100, 'gold_formula': 'C2H6'}]), core.InputContractError)
    assert not ({'target_smiles', 'target_key', 'gold_formula'} & set(inspect.signature(core.apply_rules).parameters))
    checks['malformed_ports_anchor_rule_or_forbidden_gold_inputs_rejected'] = True

    # Simulate a metric failure; None must not become an identity or alias group.
    original = core.metric.metric_key
    with mock.patch.object(core.metric, 'metric_key', side_effect=lambda s: original(s) if s == anchor else None):
        unknown = core.apply_rules(anchor, decompositions, [rule], guard=guard)
    assert unknown['status'] == 'COMPLETE_APPLICATION_WITH_UNKNOWN_METRIC' and not unknown['products']
    assert unknown['counts']['PRODUCT_METRIC_UNKNOWN'] == 2 and not unknown['counts'].get('UNCHANGED_METRIC_IDENTITY', 0)
    with mock.patch.object(core.metric, 'metric_key', return_value=None):
        assert core.apply_rules(anchor, decompositions, [rule])['status'] == 'UNKNOWN_ANCHOR_METRIC'
    checks['None_never_equals_None_as_identity'] = True
    guard()
    assert sha(HERE / 'core.py') == freeze['code_sha256'] and sha(__file__) == freeze['test_sha256']
    assert sha(HERE / 'PROTOCOL.txt') == freeze['protocol_sha256']
    for relative, expected in core.PINS.values():
        assert sha(ROOT / relative) == expected
    result = {'status': 'PASS_SYNTHETIC_ONLY', 'checks': checks,
              'cpu_seconds': time.process_time() - CPU0, 'wall_seconds': time.monotonic() - WALL0,
              'memory': limits.memory(), 'pid': os.getpid(), 'freeze_sha256': sha(HERE / 'FREEZE.json'),
              'real_datasets_or_rule_dictionaries_read': False, 'real_candidates_generated': 0,
              'development_301_read': False, 'gpu_used': False, 'population_gate_bypassed': False}
    save(HERE / 'SUMMARY.json', result)
    done.set()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
