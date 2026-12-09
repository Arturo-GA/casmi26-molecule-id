"""Cold-stage MESSAR motif activation, two-block CASE, and paired ranking."""

import argparse
from ast import literal_eval
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
import itertools
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = HERE / 'messar_s011.xlsx'
SOURCE_SHA = '8e60fe9c825f10a98eb39a2180b755fcba4340f9253f3470956992683be15e1f'
PROTON = 1.007276466621
H2 = 2.01565006446
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
sys.path.insert(0, str(ROOT / 'exp15'))
from audit_lists import PANELS, scorer


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def source_rows():
    assert digest(SOURCE) == SOURCE_SHA
    with ZipFile(SOURCE) as book:
        texts = [''.join(cell.itertext()) for cell in ElementTree.fromstring(book.read('xl/sharedStrings.xml'))]
        sheet = ElementTree.fromstring(book.read('xl/worksheets/sheet1.xml')).find(NS + 'sheetData')
    for row in list(sheet)[1:]:
        result = []
        for cell in list(row)[:8]:
            raw = cell.findtext(NS + 'v')
            result.append(texts[int(raw)] if cell.get('t') == 's' else raw)
        yield result


@lru_cache(None)
def molecule(smiles):
    return Chem.MolFromSmiles(smiles)


def macroatom(smiles):
    mol = molecule(smiles)
    if mol and len(Chem.GetMolFrags(mol)) == 1 and all(not a.GetFormalCharge() and not a.GetNumRadicalElectrons()
                                                       for a in mol.GetAtoms()):
        return Chem.MolToSmiles(mol, isomericSmiles=False)
    return None


def sites(mol):
    return tuple(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in {'C', 'N', 'O', 'S'} and a.GetTotalNumHs())


def catalogue():
    heads, motifs, patterns, rules = {}, {}, defaultdict(dict), 0
    for _, modes, values, head, _mass, _precision, _recall, f1 in source_rows():
        rules += 1
        if head not in heads:
            query = Chem.MolFromSmarts(head)
            heads[head] = query if query and query.GetNumHeavyAtoms() >= 5 else None
            motifs[head] = macroatom(head) if heads[head] is not None else None
        if heads[head] is None:
            continue
        feature_set = tuple(sorted(zip(literal_eval(modes), literal_eval(values), strict=True)))
        patterns[feature_set][head] = max(float(f1), patterns[feature_set].get(head, 0.0))
    blocks = {s: (Descriptors.ExactMolWt(molecule(s)), sites(molecule(s))) for s in set(motifs.values()) - {None}}
    return heads, motifs, patterns, {s: v for s, v in blocks.items() if v[1]}, rules


def scans_for(path):
    scans = pd.read_parquet(path, columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    return scans, scans[scans.adduct.eq('[M+H]+')]


def features(scan):
    mz, intensities = np.asarray(scan.ms2_mzs), np.asarray(scan.ms2_normalized_intensities)
    retain = np.isfinite(mz) & np.isfinite(intensities) & (intensities > 0) & (mz > PROTON) & (mz < scan.precursor_mz-1.5)
    peaks = np.sort(mz[retain][np.argsort(-intensities[retain], kind='stable')[:64]])
    including_root = np.append(peaks, scan.precursor_mz)
    upper, lower = np.tril_indices(len(including_root), -1)
    return {'mass': peaks - PROTON, 'mass_diff': np.sort(including_root[upper] - including_root[lower])}


def activate(views, patterns):
    found = set()
    for scan in views.itertuples(index=False):
        values = features(scan)
        for pattern in patterns.keys() - found:
            for mode, expected in pattern:
                arr = values[mode]
                low = np.searchsorted(arr, expected * (1 - 20e-6))
                if low >= len(arr) or arr[low] > expected * (1 + 20e-6):
                    break
            else:
                found.add(pattern)
    return sorted(found)


@lru_cache(maxsize=20000)
def combine(first, second, pinned_first, pinned_second):
    a, b = molecule(first), molecule(second)
    whole = Chem.CombineMols(a, b)
    output = set()
    for i, j in itertools.product(pinned_first, pinned_second):
        draft = Chem.RWMol(whole)
        j += a.GetNumAtoms()
        for atom_idx in (i, j):
            atom = draft.GetAtomWithIdx(atom_idx)
            if atom.GetNumExplicitHs():
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
        draft.AddBond(i, j, Chem.BondType.SINGLE)
        if Chem.SanitizeMol(draft, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE:
            output.add(Chem.MolToSmiles(draft, isomericSmiles=False))
    return sorted(output)


def assembly(active, patterns, motifs, blocks, precursors):
    valid = {motifs[head] for pattern in active for head in patterns[pattern]} & blocks.keys()
    names = sorted(blocks, key=lambda name: (blocks[name][0], name))
    masses = np.array([blocks[name][0] for name in names])
    pairs = set()
    for anchor in sorted(valid):
        weight = blocks[anchor][0]
        center = precursors + H2 - weight
        left = masses.searchsorted(center - precursors * 1e-5)
        right = masses.searchsorted(center + precursors * 1e-5, side='right')
        for lo, hi in zip(left, right, strict=True):
            pairs.update(tuple(sorted((anchor, n))) for n in names[lo:hi])
    products = {product for a, b in pairs for product in combine(a, b, blocks[a][1], blocks[b][1])}
    return len(pairs), sorted(products)


def within_mass(smiles, masses):
    mol = molecule(smiles)
    return bool(mol and len(Chem.GetMolFrags(mol)) == 1 and
                np.any(np.abs(Descriptors.ExactMolWt(mol) - masses) <= masses * 1e-5))


@lru_cache(maxsize=350000)
def contains(smiles, smarts):
    return molecule(smiles).HasSubstructMatch(QUERIES[smarts])


def evidence(smiles, active, patterns):
    votes = [max((score for head, score in patterns[signature].items() if contains(smiles, head)), default=0.0)
             for signature in active]
    return sum(votes), sum(vote > 0 for vote in votes)


def leader(rows, arm):
    ranked = sorted((r for r in rows if r[arm][1] >= 2), key=lambda r: -r[arm][0])
    if not ranked or (len(ranked) > 1 and abs(ranked[0][arm][0]-ranked[1][arm][0]) < 1e-12):
        return None
    return ranked[0]['key']


def freeze(panel, patterns, motifs, blocks, key):
    replay, source = PANELS[panel]
    query_path = source / 'blind/casmi_blind_panel.parquet'
    base_path = replay / 'replay_ranked.csv'
    receipt = read(replay / 'replay_audit.json')
    assert digest(query_path) == receipt['query_sha'] and digest(base_path) == receipt['final_sha']
    series_path = ROOT / 'exp18' / panel / 'predictions.parquet'
    assert digest(series_path) == read(series_path.parent / 'freeze.json')['output_sha']
    vt_path = replay / 'vt_lists.json'
    evidence_path = replay / 'frozen_candidate_evidence.parquet'
    sim_paths = [ROOT / 'exp01/results/novel' / f'{panel}_{sim}_ranked.parquet' for sim in ['ice', 'lotus']]
    source_hashes = {str(path.relative_to(ROOT)): digest(path)
                     for path in [query_path, base_path, series_path, vt_path, evidence_path, *sim_paths]}
    identities = pd.read_parquet(evidence_path, columns=['smiles', 'metric_key'])
    saved = dict(zip(identities.smiles, identities.metric_key, strict=True))
    def identity(s):
        return saved[s] if s in saved else key(s)
    base = {m: {identity(s) for s in line.split(';') if s}
            for m, line in pd.read_csv(base_path, keep_default_na=False).itertuples(index=False)}
    no_rescue = {m: values.copy() for m, values in base.items()}
    for path in sim_paths:
        for mid, ident in pd.read_parquet(path, columns=['molecule_id', 'metric_key']).itertuples(index=False):
            no_rescue[mid].add(ident)
    series_frame = pd.read_parquet(series_path)
    saved.update(zip(series_frame.smiles, series_frame.metric_key, strict=True))
    series = series_frame.groupby('molecule_id').smiles.agg(list).to_dict()
    virtual = read(vt_path)
    scans, protonated = scans_for(query_path)
    assert set(scans.molecule_id) == set(base)
    views = {mid: frame for mid, frame in protonated.groupby('molecule_id')}
    masses = {m: v.precursor_mz.to_numpy(dtype=float)-PROTON for m, v in views.items()}
    activated = {m: activate(v, patterns) for m, v in views.items()}
    ordered = sorted(views, key=lambda mid: (np.median(masses[mid]), mid))
    print(panel, 'inputs verified and motifs activated', len(views), flush=True)
    output = {}
    for index, (mid, donor) in enumerate(zip(ordered, ordered[1:] + ordered[:1], strict=True), 1):
        pairs, made = assembly(activated[mid], patterns, motifs, blocks, masses[mid])
        control_pairs, control_made = assembly(activated[donor], patterns, motifs, blocks, masses[mid])
        pool = {}
        for origin, smiles in [('assembly', made), ('control_assembly', control_made), ('fixed_series', series.get(mid, [])),
                               ('vt', virtual.get(mid, {}).get('smiles', []))]:
            for s in smiles:
                if not within_mass(s, masses[mid]):
                    continue
                ident = identity(s)
                if ident is None or ident in no_rescue[mid]:
                    continue
                candidate = pool.setdefault(ident, {'key': ident, 'smiles': s, 'origin': []})
                if origin not in candidate['origin']:
                    candidate['origin'].append(origin)
        for row in pool.values():
            row['actual'] = evidence(row['smiles'], activated[mid], patterns)
            row['donor'] = evidence(row['smiles'], activated[donor], patterns)
        rows = sorted(pool.values(), key=lambda row: row['key'])
        output[mid] = {'donor_id': donor, 'activation': {'actual': activated[mid], 'donor': activated[donor]},
                       'mass_compliant_pairs': pairs, 'control_mass_compliant_pairs': control_pairs,
                       'generated': len(made), 'control_generated': len(control_made), 'candidates': rows,
                       'winner': {direction: leader(rows, direction) for direction in ['actual', 'donor']}}
        if index % 25 == 0:
            print(panel, 'queries evaluated blind', index, flush=True)
    path = HERE / f'{panel}_blind.json'
    save(path, output)
    print(panel, 'frozen with positive views', len(output), 'and candidates', sum(len(r['candidates']) for r in output.values()), flush=True)
    return {'artifacts': source_hashes, 'output': digest(path), 'identities': len(base)}


def evaluate(panel, claim, patterns):
    tested = HERE / f'{panel}_blind.json'
    assert digest(tested) == claim['output'] and all(digest(ROOT / f) == value for f, value in claim['artifacts'].items())
    replay, source = PANELS[panel]
    blind = read(tested)
    rankings = pd.read_csv(replay / 'replay_ranked.csv', keep_default_na=False).set_index('molecule_id')
    names = pd.read_json(source / 'labels.json').set_index('molecule_id')
    assert set(rankings.index) == set(names.index) and len(names) == claim['identities']
    module = scorer()
    for func in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        module[func] = lru_cache(None)(module[func])
    reference = names[['smiles']]
    for mid in reference.index:
        assert mid in rankings.index
    scorer_rows = {mid: reference.loc[[mid]].reset_index() for mid in reference.index}

    def rr(mid, predictions):
        return module['score'](scorer_rows[mid], predictions, 'molecule_id')

    windows = pd.read_csv(ROOT / 'exp01/results/novel' / f'{panel}_window_truth.csv').set_index('molecule_id')
    gaps = set(windows.index[windows[['ice_rank', 'lotus_rank']].isna().all(axis=1)])
    initial = {mid: rr(mid, rankings.loc[[mid]].reset_index()) for mid in rankings.index}
    scope = {mid for mid in gaps if initial[mid] == 0}
    positive_scope = scope & blind.keys()
    metrics = {'queries': len(names), 'protonated': len(blind), 'positive_with_rule': sum(bool(d['activation']['actual']) for d in blind.values()),
               'outside_both_ice_isdb': len(gaps), 'outside_all_three': len(scope), 'outside_all_three_protonated': len(positive_scope),
               'assembly_formula_pairs': sum(r['mass_compliant_pairs'] for r in blind.values()),
               'assembly_products_before_control_filter': sum(r['generated'] for r in blind.values()),
               'control_assembly_formula_pairs': sum(r['control_mass_compliant_pairs'] for r in blind.values()),
               'control_products_before_control_filter': sum(r['control_generated'] for r in blind.values()),
               'candidate_total': sum(len(d['candidates']) for d in blind.values()), 'base_mrr': float(np.mean(list(initial.values())))}
    exact, rows = [], []
    for mid, entry in blind.items():
        candidate = next((c for c in entry['candidates'] if c['key'] == names.at[mid, 'truth_metric_key']), None)
        if candidate:
            exact.append({'id': mid, 'name': names.at[mid, 'name'], **candidate})
    metrics['known_in_pool'] = exact
    metrics['scope_with_true_motif'] = {}
    metrics['arms'] = {}
    for arm in ('actual', 'donor'):
        evidence_count = sum(evidence(names.at[mid, 'smiles'], [tuple(map(tuple, p)) for p in blind[mid]['activation'][arm]], patterns)[1] > 0
                             for mid in positive_scope)
        metrics['scope_with_true_motif'][arm] = evidence_count
        final = initial.copy()
        changed = set()
        for mid, entry in blind.items():
            selected = entry['winner'][arm]
            if selected is None:
                continue
            changed.add(mid)
            row = next(r for r in entry['candidates'] if r['key'] == selected)
            before = [s for s in rankings.at[mid, 'smiles'].split(';') if s][:24]
            pred = pd.DataFrame({'molecule_id': [mid], 'smiles': [';'.join([*before, row['smiles']])]})
            final[mid] = rr(mid, pred)
        rescued = [names.at[mid, 'name'] for mid in sorted(changed) if initial[mid] == 0 < final[mid]]
        lost = [names.at[mid, 'name'] for mid in sorted(changed) if initial[mid] > 0 == final[mid]]
        metrics['arms'][arm] = {'changes': len(changed), 'delta_mrr': float(np.mean([final[mid]-initial[mid] for mid in initial])),
                                'rescued': rescued, 'lost': lost}
        rows.extend({'molecule_id': mid, 'arm': arm, 'before': initial[mid], 'after': final[mid]} for mid in initial)
    pd.DataFrame(rows).to_csv(HERE / f'{panel}_paired.csv', index=False)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate'])
    parser.add_argument('--repo', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    assert rdBase.rdkitVersion == '2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    QUERIES, concrete, rulesets, library, count = catalogue()
    stamp = HERE / 'freeze.json'
    protocol_hash = digest(HERE / 'PROTOCOL.md')
    if args.phase == 'freeze':
        claims = {panel: freeze(panel, rulesets, concrete, library, lru_cache(None)(metric_key)) for panel in PANELS}
        save(stamp, {'protocol': protocol_hash, 'script': digest(Path(__file__)), 'rules': count, 'patterns': len(rulesets),
                     'macroatoms': len(library), 'panels': claims})
    else:
        claims = read(stamp)
        assert claims['protocol'] == protocol_hash and claims['script'] == digest(Path(__file__))
        save(HERE / 'results.json', {panel: evaluate(panel, claim, rulesets) for panel, claim in claims['panels'].items()})
