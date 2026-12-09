"""Blind generation of one-step exocyclic substituent moves from Exp19 parents."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import perf_counter

import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, Descriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'run'
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key

PANELS = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel', 'mfsa': 'exp29'}
BASELINES = {'rypar': 'exp03/base531/results', 'ciead': 'exp03/base531/ciead/results', 'myco': 'exp07/base531/results'}


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')


def moves(parent):
    molecule = Chem.MolFromSmiles(parent)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        return {}, 0, 0, 0
    Chem.RemoveStereochemistry(molecule)
    formula = rdMolDescriptors.CalcMolFormula(molecule, separateIsotopes=True)
    charge = Chem.GetFormalCharge(molecule)
    key = metric_key(parent)
    edits = set()
    for ring in molecule.GetRingInfo().AtomRings():
        if len(ring) != 6 or any(not molecule.GetAtomWithIdx(index).GetIsAromatic() for index in ring):
            continue
        carbons = [index for index in ring if molecule.GetAtomWithIdx(index).GetAtomicNum() == 6]
        destinations = [index for index in carbons if molecule.GetAtomWithIdx(index).GetTotalNumHs() == 1]
        for source in carbons:
            atom = molecule.GetAtomWithIdx(source)
            for bond in atom.GetBonds():
                branch = bond.GetOtherAtomIdx(source)
                if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE or branch in ring:
                    continue
                edits.update((source, branch, destination) for destination in destinations if destination != source)
    raw_products = defaultdict(int)
    invalid = 0
    for source, branch, target in sorted(edits):
        editable = Chem.RWMol(molecule)
        editable.RemoveBond(source, branch)
        if len(Chem.GetMolFrags(editable)) != 2:
            invalid += 1
            continue
        editable.AddBond(target, branch, Chem.BondType.SINGLE)
        target_atom = editable.GetAtomWithIdx(target)
        target_atom.SetNumExplicitHs(0)
        editable.GetAtomWithIdx(source).SetNoImplicit(False)
        if (Chem.SanitizeMol(editable, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE
                or len(Chem.GetMolFrags(editable)) != 1 or Chem.GetFormalCharge(editable) != charge
                or rdMolDescriptors.CalcMolFormula(editable, separateIsotopes=True) != formula):
            invalid += 1
            continue
        raw_products[Chem.MolToSmiles(editable)] += 1
    valid = {}
    clones = 0
    for smiles, count in sorted(raw_products.items()):
        product_key = metric_key(smiles)
        if not product_key:
            invalid += count
        elif product_key == key:
            clones += count
        else:
            mol = Chem.MolFromSmiles(smiles)
            alias = Chem.MolToInchiKey(mol)[:14]
            if product_key not in valid:
                valid[product_key] = {'smiles': smiles, 'paths': 0, 'aliases': [], 'mass': Descriptors.ExactMolWt(mol)}
            valid[product_key]['paths'] += count
            valid[product_key]['aliases'].append(alias)
    return valid, len(edits), invalid, clones


def read_sources(panel):
    blind = ROOT / PANELS[panel] / 'blind/casmi_blind_panel.parquet'
    if panel == 'mfsa':
        exp19 = ROOT / 'exp29/exp19_full'
        replay = ROOT / 'exp29/local_control'
        parents = exp19 / 'fresh.parquet'
        baseline = replay / 'full1_pool_top25.csv'
        receipt, check = load(exp19 / 'freeze.json'), load(replay / 'full1_freeze.json')
        assert digest(parents) == receipt['artifacts'][parents.name]
        assert digest(baseline) == check['artifacts'][baseline.name]
        assert digest(blind) == receipt['panel'] == check['panel']['sha256']
    else:
        exp19 = ROOT / 'exp19/run/blind'
        replay = ROOT / BASELINES[panel]
        parents = exp19 / panel / 'fresh_ranked.parquet'
        baseline = replay / 'replay_ranked.csv'
        receipt, check = load(exp19 / 'prediction_freeze.json'), load(replay / 'replay_audit.json')
        assert digest(parents) == receipt['panels'][panel]['files'][parents.name]
        assert digest(blind) == check['query_sha'] and digest(baseline) == check['final_sha']
    return blind, parents, baseline


def select_panel(panel, workers):
    blind, parent_path, baseline_path = read_sources(panel)
    source = defaultdict(list)
    for row in pq.read_table(parent_path).to_pylist():
        source[row['molecule_id']].append(row)
    views = pq.read_table(blind, columns=['molecule_id', 'precursor_mz', 'ionization_mode', 'adduct']).to_pylist()
    with baseline_path.open(encoding='utf-8-sig', newline='') as handle:
        baseline = {r['molecule_id']: [s for s in r['smiles'].split(';') if s] for r in csv.DictReader(handle)}
    assert set(baseline) == {r['molecule_id'] for r in views}
    raw_smiles = sorted({s for ranked in baseline.values() for s in ranked})
    baseline_keys = dict(zip(raw_smiles, workers.map(metric_key, raw_smiles, chunksize=16), strict=True))
    queries = {}
    for mid, ranked in baseline.items():
        ordered = sorted(source[mid], key=lambda row: (row['rank_low'], row['rank_high'], row['metric_key'], row['smiles']))
        candidates = {}
        for row in ordered:
            candidates.setdefault(row['metric_key'], row)
        parents = list(candidates.values())[:5]
        boundary_tie = len(parents) == 5 and any(row['rank_low'] <= 5 < row['rank_high'] for row in parents)
        queries[mid] = {'parents': [{'key': r['metric_key'], 'smiles': r['smiles']} for r in parents],
                        'parent_cut_tie': boundary_tie, 'exp19_keys': sorted(candidates), 'base': [baseline_keys[s] for s in ranked]}
    inputs = {path.relative_to(ROOT).as_posix(): digest(path) for path in (blind, parent_path, baseline_path)}
    return queries, inputs


def run():
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    check = {file.name: digest(file) for file in (HERE / 'PROTOCOL.md', HERE / 'generate.py', HERE / 'score.py', HERE / 'evaluate.py')}
    inputs, outputs = {}, {}
    with ProcessPoolExecutor(max_workers=5) as workers:
        for panel in PANELS:
            queries, session = select_panel(panel, workers)
            inputs.update(session)
            parents = sorted({row['smiles'] for q in queries.values() for row in q['parents']})
            graphs = dict(zip(parents, workers.map(moves, parents, chunksize=5), strict=True))
            for mid, query in queries.items():
                output = {}
                counts = defaultdict(int)
                for parent in query['parents']:
                    products, edits, invalid, clones = graphs[parent['smiles']]
                    counts['edits'] += edits
                    counts['invalid'] += invalid
                    counts['self_equivalents'] += clones
                    for key, info in products.items():
                        candidate = output.setdefault(key, {'smiles': info['smiles'], 'paths': 0, 'parents': [], 'aliases': [], 'mass': info['mass']})
                        candidate['smiles'] = min(candidate['smiles'], info['smiles'])
                        candidate['parents'].append(parent['key'])
                        candidate['paths'] += info['paths']
                        candidate['aliases'] = sorted(set(candidate['aliases']) | set(info['aliases']))
                query['products'] = {key: item for key, item in output.items() if key not in {p['key'] for p in query['parents']}}
                counts['other_parent_equivalents'] = len(output) - len(query['products'])
                query['chemistry'] = dict(counts)
            target = OUT / f'{panel}_generated.json'
            dump(target, queries)
            outputs[panel] = digest(target)
            print(panel, 'queries', len(queries), 'parents', len(parents),
                  'rows', sum(len(row['products']) for row in queries.values()), flush=True)
    dump(OUT / 'generation_freeze.json', {'inputs': inputs, 'code': check, 'generated': outputs, 'seconds': perf_counter() - started})


if __name__ == '__main__':
    run()
