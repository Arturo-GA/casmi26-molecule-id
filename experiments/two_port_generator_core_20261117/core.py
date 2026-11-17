"""Pinned two-port rule application. No dataset reads, ranking, or target structure."""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    'tc01': ('experiments/two_port_composition_20261117/census.py', '524322a0a10c614ff6b8f8591169d5c70cab2013cd98d26440e371c0fee34b26'),
    'one_port': ('experiments/structural_transform_pairs_20261117/census.py', 'a8924f0c313654b6e35c410738bc02007fead25d5b5a27cd5d1a1df561d7a71a'),
    'tg01': ('experiments/transform_compositional_generator_20261117/generator.py', '75aca716a22f4282238aebf35566fc4622d176a903cef5862d06d9d0d7b94175'),
    'metric': ('tools/metric_key.py', '1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'),
}
KEY = re.compile(r'[A-Z]{14}\Z')


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def load_pinned(name, module_name):
    relative, expected = PINS[name]
    path = ROOT / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('PIN_MISMATCH_' + name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


assert rdBase.rdkitVersion == '2026.03.3'
# Pin the transitive source before either helper can import it.
assert hashlib.sha256((ROOT / PINS['one_port'][0]).read_bytes()).hexdigest() == PINS['one_port'][1]
tc = load_pinned('tc01', 'tc01_two_port_application_helper')
assert hashlib.sha256(Path(tc.old.__file__).read_bytes()).hexdigest() == PINS['one_port'][1]
mass = load_pinned('tg01', 'tg01_two_port_mass_helper')
metric = load_pinned('metric', 'tc01_two_port_metric_helper')


class InputContractError(ValueError):
    """Malformed supplied decomposition/rule: fail rather than silently omit it."""


class MetricCache:
    """Exact-text cache populated only by the pinned metric implementation."""
    def __init__(self):
        self._values = {}

    def get(self, smiles):
        if smiles not in self._values:
            value = metric.metric_key(smiles)
            self._values[smiles] = value if isinstance(value, str) and KEY.fullmatch(value) else None
        return self._values[smiles]


def fragment(value, *, connected):
    if not isinstance(value, str):
        raise InputContractError('FRAGMENT_NOT_TEXT')
    mol = Chem.MolFromSmiles(value)
    if mol is None:
        raise InputContractError('INVALID_FRAGMENT')
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum():
            raise InputContractError('ATOM_MAP_OUTSIDE_CONTRACT')
        if atom.GetAtomicNum() and (atom.GetIsotope() or atom.GetNumRadicalElectrons()):
            raise InputContractError('ISOTOPE_OR_RADICAL_OUTSIDE_CONTRACT')
    ports = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(ports) != 2 or {a.GetIsotope() for a in ports} != {1, 2}:
        raise InputContractError('TWO_DISTINCT_PORTS_REQUIRED')
    if any(a.GetDegree() != 1 or a.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE for a in ports):
        raise InputContractError('PORT_BOND_MUST_BE_SINGLE')
    pieces = Chem.GetMolFrags(mol)
    if len(pieces) not in ((1,) if connected else (1, 2)):
        raise InputContractError('FRAGMENT_COMPONENTS_OUTSIDE_CONTRACT')
    if any(not any(mol.GetAtomWithIdx(i).GetAtomicNum() == 0 for i in p) for p in pieces):
        raise InputContractError('CORE_COMPONENT_WITHOUT_PORT')
    return tc.text(mol), mol


def canonical_rule(va, vb, frequency_train_pairs=1):
    """Normalize a supplied/toy rule; this function does not create FIT evidence."""
    va, ma = fragment(va, connected=True)
    vb, mb = fragment(vb, connected=True)
    if not (1 <= tc.heavy(ma) <= 6 and 1 <= tc.heavy(mb) <= 6):
        raise InputContractError('VARIABLE_SIZE_OUTSIDE_TC01')
    if type(frequency_train_pairs) is not int or frequency_train_pairs <= 0:
        raise InputContractError('INVALID_FREQUENCY')
    x, y = tc.rule_key(va, vb)
    return {'Va': x, 'Vb': y, 'frequency_train_pairs': frequency_train_pairs,
            'port_orbit': [list(p) for p in sorted({(x, y), (tc.swap_text(x), tc.swap_text(y))})]}


def _read_decomposition(item):
    if isinstance(item, dict):
        if set(item) - {'core', 'variable', 'core_components'}:
            raise InputContractError('UNKNOWN_DECOMPOSITION_FIELD')
        core, variable = item['core'], item['variable']
        kind = item.get('core_components')
    elif isinstance(item, (list, tuple)) and len(item) in (2, 3):
        core, variable = item[:2]
        kind = item[2] if len(item) == 3 else None
    else:
        raise InputContractError('INVALID_DECOMPOSITION_SCHEMA')
    core, cm = fragment(core, connected=False)
    variable, vm = fragment(variable, connected=True)
    if kind is not None and kind != len(Chem.GetMolFrags(cm)):
        raise InputContractError('CORE_COMPONENT_COUNT_MISMATCH')
    return core, variable, cm, vm


def _sum_inventory(a, b):
    return {z: a.get(z, 0) + b.get(z, 0) for z in a.keys() | b.keys()}


def apply_rules(anchor_smiles, decompositions, canonical_rules, *, observations=None,
                metric_cache=None, guard=lambda: None):
    """Unranked products, all paths, exact metric dedup; no query/gold structure input.

    Scope is only supplied decompositions. Caller owns FIT provenance and budget.
    Optional observations contain only measured precursor_mz and adduct fields.
    """
    guard()
    cache = metric_cache if metric_cache is not None else MetricCache()
    if type(cache) is not MetricCache:
        raise InputContractError('PINNED_METRIC_CACHE_REQUIRED')
    parent, parent_inventory, parent_mass = mass.neutral_inventory(anchor_smiles)
    parent_mol = Chem.MolFromSmiles(parent)
    parent_n = tc.heavy(parent_mol)
    anchor_key = cache.get(parent)
    counts = collections.Counter()

    def empty(status, reason):
        return {'status': status, 'products': [], 'abstention': reason,
                'counts': dict(counts), 'attempts': 0, 'paths_preserved': 0,
                'mass_filter_applied': observations is not None,
                'scope': 'SUPPLIED_DECOMPOSITIONS_ONLY', 'ranked': False}

    if anchor_key is None:
        return empty('UNKNOWN_ANCHOR_METRIC', 'ANCHOR_METRIC_UNKNOWN')
    checked = None
    if observations is not None:
        if any(set(obs) - {'precursor_mz', 'adduct'} for obs in observations):
            raise InputContractError('OBSERVATIONS_ALLOW_ONLY_MEASURED_MZ_AND_ADDUCT')
        try:
            checked, _ = mass.mass_context(observations)
        except mass.OutsideDomain as error:
            return empty('OUTSIDE_MASS_CONTEXT', str(error))

    unique_rules = {}
    for supplied in canonical_rules:
        guard()
        if set(supplied) - {'Va', 'Vb', 'frequency_train_pairs', 'port_orbit'}:
            raise InputContractError('UNKNOWN_RULE_FIELD')
        rule = canonical_rule(supplied['Va'], supplied['Vb'], supplied['frequency_train_pairs'])
        if (rule['Va'], rule['Vb']) != (supplied['Va'], supplied['Vb']):
            raise InputContractError('RULE_NOT_IN_CANONICAL_JOINT_GAUGE')
        if 'port_orbit' in supplied and supplied['port_orbit'] != rule['port_orbit']:
            raise InputContractError('RULE_ORBIT_MISMATCH')
        key = (rule['Va'], rule['Vb'])
        if key in unique_rules and unique_rules[key] != rule:
            raise InputContractError('DUPLICATE_RULE_FREQUENCY_CONFLICT')
        unique_rules[key] = rule

    oriented_rules = collections.defaultdict(list)
    for key, rule in sorted(unique_rules.items()):
        for va, vb in rule['port_orbit']:
            if va != vb:
                oriented_rules[va].append((key, vb, rule['frequency_train_pairs']))
    normalized = set()
    for supplied in decompositions:
        guard()
        core, var, cm, vm = _read_decomposition(supplied)
        if tc.heavy(cm) < 10 or tc.heavy(cm) * 10 < parent_n * 7 or not 1 <= tc.heavy(vm) <= 6:
            raise InputContractError('DECOMPOSITION_SIZE_OUTSIDE_TC01')
        if tc.reconstruct(core, var) != parent:
            raise InputContractError('DECOMPOSITION_DOES_NOT_RECONSTRUCT_ANCHOR')
        ci, cq = tc.inventory(cm)
        vi, vq = tc.inventory(vm)
        if _sum_inventory(ci, vi) != parent_inventory or cq + vq != 0:
            raise InputContractError('ANCHOR_INVENTORY_MISMATCH')
        normalized.update(tc.joint_ports(cm, vm))

    products = {}
    attempts = 0
    for core, va in sorted(normalized):
        guard()
        ci, cq = tc.inventory(Chem.MolFromSmiles(core))
        ai, aq = tc.inventory(Chem.MolFromSmiles(va))
        for rule_key, vb, frequency in oriented_rules.get(va, ()):
            guard()
            attempts += 1
            bi, bq = tc.inventory(Chem.MolFromSmiles(vb))
            if aq != bq or cq + bq != 0:
                counts['INCOMPATIBLE_CHARGE'] += 1
                continue
            try:
                rebuilt = tc.reconstruct(core, vb)
                product, composition, product_mass = mass.neutral_inventory(rebuilt)
            except (AssertionError, ValueError, RuntimeError):
                counts['RECONSTRUCTION_REJECTED'] += 1
                continue
            if _sum_inventory(ci, bi) != composition or tc.delta(ai, bi) != tc.delta(parent_inventory, composition):
                raise AssertionError('PRODUCT_ELEMENTAL_DELTA_MISMATCH')
            if tc.heavy(Chem.MolFromSmiles(core)) * 10 < tc.heavy(Chem.MolFromSmiles(product)) * 7:
                counts['PRODUCT_CORE_FRACTION_OUTSIDE_TC01'] += 1
                continue
            delta = tc.delta(parent_inventory, composition)
            delta_mass = sum(mass.PT.GetMostCommonIsotopeMass(z) * n for z, n in delta.items())
            if not math.isclose(product_mass - parent_mass, delta_mass, rel_tol=0, abs_tol=1e-6):
                raise AssertionError('PRODUCT_EXACT_MASS_DELTA_MISMATCH')
            try:
                errors = [abs(mass.ion_mz(composition, adduct) - mz) / tol for adduct, mz, tol in checked] if checked is not None else []
            except mass.OutsideDomain:
                counts['ION_COMPOSITION_OUTSIDE_DOMAIN'] += 1
                continue
            if errors and max(errors) > 1:
                counts['MASS_INCOMPATIBLE'] += 1
                continue
            key = cache.get(product)
            if key is None:
                counts['PRODUCT_METRIC_UNKNOWN'] += 1
                continue
            if key == anchor_key:
                counts['UNCHANGED_METRIC_IDENTITY'] += 1
                continue
            path = {'anchor_smiles': parent, 'core': core, 'Va': va, 'Vb': vb,
                    'canonical_rule': list(rule_key), 'product_smiles': product,
                    'frequency_train_pairs': frequency,
                    'signed_element_delta': {str(z): n for z, n in sorted(delta.items())},
                    'neutral_mass_delta': delta_mass,
                    'max_normalized_mass_error': max(errors) if errors else None}
            path_id = digest(json.dumps(path, sort_keys=True, separators=(',', ':')))
            entry = products.setdefault(key, {'aliases': set(), 'paths': {}})
            entry['aliases'].add(product)
            entry['paths'][path_id] = path
    output = []
    for key, entry in sorted(products.items()):
        aliases = sorted(entry['aliases'], key=lambda s: (digest(s), s))
        output.append({'metric_key': key, 'smiles': aliases[0], 'aliases': aliases,
                       'paths': [entry['paths'][p] for p in sorted(entry['paths'])]})
    return {'status': 'COMPLETE_APPLICATION_WITH_UNKNOWN_METRIC' if counts['PRODUCT_METRIC_UNKNOWN'] else 'COMPLETE_APPLICATION',
            'products': output, 'counts': dict(counts), 'attempts': attempts,
            'paths_preserved': sum(len(p['paths']) for p in output),
            'abstention': None if output else 'NO_VALID_PRODUCT',
            'mass_filter_applied': checked is not None,
            'scope': 'SUPPLIED_DECOMPOSITIONS_ONLY', 'ranked': False}
