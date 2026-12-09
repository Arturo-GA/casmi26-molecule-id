"""Audit measured TIMS-Bench standards and search the three blind CASMI panels."""

from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'data'
sys.path[:0] = [str(ROOT / 'exp03/panel'), str(ROOT / 'exp05')]
from build import REFERENCES, TRAIN, heavy_formula, metric_key, reference_census, train_census
from pilot import MASS_PPM, MIN_MATCHED, MIN_SCORE, bounds, match, panel_queries, peaks


PANELS = {name: ROOT / relative / 'blind/casmi_blind_panel.parquet' for name, relative in {
    'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel'}.items()}
FILES = {'plant': 'plant_spikein_lib.pq', 'reframe': 'reframe_spikein_lib.pq',
         'reframe_ccs': 'reframe_ms2s_with_ccs.parquet'}
OFFSETS = {'+': 1.007276466621, '-': -1.007276466621}


def catalogue(plant_keys):
    plant_blocks = {key[:14] for key in plant_keys}
    result = defaultdict(set)
    with (DATA / 'reframe_smiles_list.csv').open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['canonical_ikey'] and row['smile']:
                result[row['canonical_ikey'][:14]].add(row['smile'])
    sources = [(TRAIN, 'inchikey14', 'normalized_smiles'),
               (REFERENCES / 'ext_meta.parquet', 'key', 'normalized_smiles'),
               (REFERENCES / 'spectra.parquet', 'key', 'smiles'),
               (ROOT / 'exp05/data/lotus_structures.parquet', 'raw_key', 'smiles')]
    for path, block_column, smiles_column in sources:
        metadata = pq.ParquetFile(path).schema_arrow.names
        if block_column not in metadata:
            block_column = next(c for c in ('key', 'ik14', 'inchikey14', 'inchikey') if c in metadata)
        rows = pq.read_table(path, columns=list({block_column, smiles_column}))
        blocks = pc.utf8_slice_codeunits(rows[block_column], 0, 14)
        selected = rows.filter(pc.is_in(blocks, value_set=pa.array(sorted(plant_blocks), type=blocks.type)))
        for row in selected.to_pylist():
            if row[smiles_column]:
                result[row[block_column][:14]].add(row[smiles_column])
    for row in json.loads((DATA / 'plant_structures.json').read_text(encoding='utf-8')) if (DATA / 'plant_structures.json').is_file() else ():
        result[row['key'][:14]].add(row['smiles'])
    return result


def resolve(key, candidates):
    groups = defaultdict(list)
    for smiles in candidates:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        resolved = Chem.MolToInchiKey(mol)
        if resolved[:14] != key[:14]:
            continue
        official = metric_key(smiles)
        if official:
            groups[official].append((resolved != key, smiles, mol))
    if len(groups) != 1:
        return None
    official, possible = next(iter(groups.items()))
    fallback, smiles, mol = min(possible, key=lambda row: row[:2])
    return official, smiles, mol, fallback


def read_standard_tables():
    tables = {name: pq.read_table(DATA / path).to_pylist() for name, path in FILES.items()}
    plant_keys = {row['inchikey_2d'] for row in tables['plant']}
    structures = catalogue(plant_keys)
    return tables, structures


def json_vector(value):
    return json.loads(value) if isinstance(value, str) else value


def ions(rows, structure_for_key):
    counts = Counter(rows=len(rows), published_keys=len({row['inchikey_2d'] for row in rows}))
    official_keys = set()
    missing = set()
    output = []
    for row in rows:
        key = row['inchikey_2d']
        resolved = structure_for_key.get(key)
        if resolved is None:
            missing.add(key)
            continue
        official, smiles, mol, fallback = resolved
        official_keys.add(official)
        counts['rows_with_structure'] += 1
        counts['rows_with_full_key_structure'] += not fallback
        precursor = row['precursor_mz']
        if not precursor or not np.isfinite(precursor):
            continue
        mass = Descriptors.ExactMolWt(mol)
        choices = [polarity for polarity, offset in OFFSETS.items()
                   if abs(precursor / (mass + offset) - 1) <= MASS_PPM and Chem.GetFormalCharge(mol) == 0]
        mz, w = peaks(json_vector(row['normalized_mzs']), json_vector(row['normalized_intensities']), precursor)
        if len(mz) < MIN_MATCHED:
            continue
        counts['matches_fragment_count_and_structure'] += 1
        if len(choices) != 1:
            continue
        counts['eligible_spectra'] += 1
        output.append((official, smiles, mol, key[:14], choices[0], precursor, mz, w))
    counts['resolved_official_identities'] = len(official_keys)
    counts['eligible_official_identities'] = len({row[0] for row in output})
    return counts, sorted(missing), output


def spectral_fingerprint(row):
    return (row['inchikey_2d'], row['precursor_mz'], tuple(json_vector(row['normalized_mzs'])),
            tuple(json_vector(row['normalized_intensities'])))


def examine(spectra, index, new_keys):
    windows, new_windows, hits, new_hits = (defaultdict(set) for _ in range(4))
    proposals = defaultdict(dict)
    for key, smiles, _, _, polarity, precursor, mz, weights in spectra:
        for query in bounds(index, precursor, polarity):
            unit = (query.panel, query.mid)
            windows[query.panel].add(query.mid)
            if key in new_keys:
                new_windows[query.panel].add(query.mid)
            cosine, matched = match(query, mz, weights)
            if cosine < MIN_SCORE or matched < MIN_MATCHED:
                continue
            hits[query.panel].add(query.mid)
            if key in new_keys:
                new_hits[query.panel].add(query.mid)
                previous = proposals[unit].get(key)
                if previous is None or cosine > previous['cosine']:
                    proposals[unit][key] = dict(key=key, smiles=smiles, cosine=round(cosine, 8),
                                                fragments=matched, query_spectrum=query.spectrum_id, precursor=precursor)
    summary = {name: dict(mass=len(windows[name]), mass_novel=len(new_windows[name]), spectral=len(hits[name]),
                         spectral_novel=len(new_hits[name])) for name in PANELS}
    return summary, proposals


def unassigned_ion_bound():
    totals, index = panel_queries(PANELS)
    result = {}
    for name, path in FILES.items():
        mass, spectral = defaultdict(set), defaultdict(set)
        for row in pq.read_table(DATA / path).to_pylist():
            precursor = row['precursor_mz']
            if not precursor or not np.isfinite(precursor):
                continue
            options = [query for polarity in index for query in bounds(index, precursor, polarity)]
            if not options:
                continue
            mz, weights = peaks(json_vector(row['normalized_mzs']), json_vector(row['normalized_intensities']), precursor)
            for query in options:
                mass[query.panel].add(query.mid)
                cosine, n = match(query, mz, weights)
                if n >= MIN_MATCHED and cosine >= MIN_SCORE:
                    spectral[query.panel].add((query.mid, row['inchikey_2d'][:14]))
        result[name] = {panel: dict(mass=len(mass[panel]), spectral=len({mid for mid, _ in spectral[panel]}),
                                    pairs=sorted(spectral[panel])) for panel in totals}
    (HERE / 'unassigned_ion_bound.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


def raw_block_census():
    sources = [TRAIN, REFERENCES / 'ext_meta.parquet', REFERENCES / 'spectra.parquet']
    known = {}
    for path in sources:
        columns = pq.ParquetFile(path).schema_arrow.names
        key = next(c for c in ('inchikey14', 'key', 'ik14', 'inchikey') if c in columns)
        known[path.name] = {k[:14] for k in pq.read_table(path, columns=[key])[key].unique().to_pylist() if k}
    all_known = set.union(*known.values())
    out = {}
    for name, filename in FILES.items():
        rows = pq.read_table(DATA / filename, columns=['inchikey_2d'])['inchikey_2d']
        keys = {k[:14] for k in rows.unique().to_pylist() if k}
        overlaps = {source: len(keys & present) for source, present in known.items()}
        out[name] = dict(source_keys=len(keys), raw_overlap=overlaps, raw_no_overlap=len(keys - all_known))
    (HERE / 'raw_block_census.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


def main():
    RDLogger.DisableLog('rdApp.*')
    tables, catalogue_by_key = read_standard_tables()
    mapping = {key: resolve(key, catalogue_by_key[key[:14]])
               for key in {row['inchikey_2d'] for rows in tables.values() for row in rows}}
    train_blocks = set(pq.read_table(TRAIN, columns=['inchikey14'])['inchikey14'].unique().to_pylist())
    analyses = {}
    all_scans, formulas = defaultdict(list), defaultdict(set)
    same_train_block = set()
    for name, rows in tables.items():
        count, unresolved, spectra = ions(rows, mapping)
        analyses[name] = (count, unresolved, spectra)
        print(name, count, flush=True)
        for key, smiles, mol, raw, *_ in spectra:
            if raw in train_blocks:
                same_train_block.add(key)
            if not any(entry[1]['smiles'] == smiles for entry in all_scans[key]):
                all_scans[key].append((name, {'smiles': smiles}, None, raw))
            formulas[heavy_formula(mol)].add(key)

    undecided = set(all_scans) - same_train_block
    remaining = {formula: keys & undecided for formula, keys in formulas.items() if keys & undecided}
    train_detail, reference_hashes = {}, {}
    train, reference = same_train_block, {}
    if remaining:
        train_canonical, train_detail = train_census(remaining, {k: all_scans[k] for k in undecided})
        train = train | train_canonical
        reference, reference_hashes = reference_census(remaining)
    new = set(all_scans) - train - set(reference)
    totals, index = panel_queries(PANELS)
    results = {name: {'queries': len(ids)} for name, ids in totals.items()}
    library_stats = {}
    proposals = []
    for name, (count, unresolved, spectra) in analyses.items():
        keys = {row[0] for row in spectra}
        library_stats[name] = dict(count, unresolved_keys=unresolved, in_train=len(keys & train),
                                   outside_train_checked_in_references=len(keys & undecided),
                                   in_any_reference_among_checked=len(keys & reference.keys()), novel=len(keys & new))
        panel_results, candidate_groups = examine(spectra, index, new)
        for panel, summary in panel_results.items():
            results[panel][name] = summary
        for (panel, mid), candidates in sorted(candidate_groups.items()):
            proposals.append(dict(panel=panel, molecule_id=mid, library=name, candidates=list(candidates.values())))

    reframe = [Counter(spectral_fingerprint(row) for row in tables[name]) for name in ('reframe', 'reframe_ccs')]
    output = dict(libraries=library_stats, blind_panels=results, train=train_detail, reference_sha256=reference_hashes,
                  exact_train_connectivities=len(same_train_block), canonical_census_needed=len(undecided),
                  reframe_exact_spectral_multiset_same=reframe[0] == reframe[1],
                  reframe_exact_spectral_multiset_intersection=sum((reframe[0] & reframe[1]).values()),
                  blind_panel_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in PANELS.items()})
    (HERE / 'summary.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    (HERE / 'proposals.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in proposals), encoding='utf-8')
    print(json.dumps(output, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--unassigned-ion-bound', action='store_true')
    mode.add_argument('--raw-block-census', action='store_true')
    args = parser.parse_args()
    if args.unassigned_ion_bound:
        unassigned_ion_bound()
    elif args.raw_block_census:
        raw_block_census()
    else:
        main()
