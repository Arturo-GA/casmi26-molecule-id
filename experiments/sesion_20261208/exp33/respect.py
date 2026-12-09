"""Describe overlaps from the historical ReSpect export after Exp33 is frozen."""

from collections import Counter, defaultdict
from functools import lru_cache
import argparse
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from case import HERE, ROOT, PANELS, digest, read, save

sys.path.insert(0, str(ROOT / 'exp06'))
from coverage import heavy_formula, mona_rows, normalized_adduct, records_from_array


def profile_score(query_mz, query_values, peaks, precursor):
    vals = np.array([[float(x) for x in pair.split(':')] for pair in peaks.split()], dtype=float)
    vals = vals[np.isfinite(vals).all(axis=1) & (vals[:, 0] < precursor-1.5) & (vals[:, 1] > 0)]
    mz, values = vals[:, 0], vals[:, 1]
    if not len(query_mz) or not len(mz):
        return 0.0, 0
    a, b = np.sqrt(values / values.sum()), np.sqrt(query_values / query_values.sum())
    connections = [(a[i] * b[j], i, j) for i, j in zip(*np.where(abs(mz[:, None]-query_mz) <= 0.02), strict=True)]
    used_a, used_b, dot = set(), set(), 0.0
    for score, i, j in sorted(connections, reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            dot += score
    return float(dot), len(used_a)


def references(path, key, target_compositions):
    counts, result, meta = Counter(), defaultdict(list), {}
    structures = set()
    with ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if name.endswith('.json')]
        with archive.open(member) as file:
            ion_types = {item['id']: next((attr['value'] for attr in item['metaData']
                                          if attr['name'].casefold() == 'ion type' and not attr.get('computed')), None)
                         for item in records_from_array(io.TextIOWrapper(file, encoding='utf-8-sig'))}
    for row in mona_rows(path, meta):
        counts['records'] += 1
        smi = row['smiles']
        if not smi and row['inchi']:
            parsed = Chem.MolFromInchi(row['inchi'])
            smi = Chem.MolToSmiles(parsed) if parsed else None
        parsed = Chem.MolFromSmiles(smi) if smi else None
        if parsed is None:
            counts['no_readable_structure'] += 1
            continue
        counts['with_readable_structure'] += 1
        structures.add(smi)
        row['adduct'] = normalized_adduct(ion_types[row['spectrum_id']])
        if row['predicted'] == 'false' and row['adduct'] in {'[M+H]+', '[M-H]-'} and str(row['ms_level']).lower() in {'2', 'ms2', 'ms/ms'}:
            counts['ms2_with_proton_adduct'] += 1
        if heavy_formula(parsed) in target_compositions:
            counts['with_comparable_heavy_atoms'] += 1
            identity = key(smi)
            if identity:
                result[identity].append(row)
    return result, {'spectra': dict(counts), 'distinct_structure_strings': len(structures),
                    'unique_keys_with_comparable_heavy_atoms': len(result), **meta}


def inspect(panel, rows, key):
    replay, source = PANELS[panel]
    control = pd.read_csv(replay / 'replay_ranked.csv', keep_default_na=False).set_index('molecule_id').smiles
    labels = pd.read_json(source / 'labels.json').set_index('molecule_id')
    scans = pd.read_parquet(source / 'blind/casmi_blind_panel.parquet')
    windows = pd.read_csv(ROOT / 'exp01/results/novel' / f'{panel}_window_truth.csv').set_index('molecule_id')
    limited = windows.index[windows[['ice_rank', 'lotus_rank']].isna().all(axis=1)]
    outcomes = []
    for mid, label in labels.iterrows():
        if label.truth_metric_key not in rows:
            continue
        official_smiles = label.smiles
        exists = label.truth_metric_key in {key(sm) for sm in control[mid].split(';') if sm}
        scans_mid = scans[scans.molecule_id.eq(mid)]
        observations = []
        for row in rows[label.truth_metric_key]:
            matching = scans_mid[scans_mid.adduct.eq(row['adduct'])]
            if str(row['ms_level']).lower() not in {'2', 'ms2', 'ms/ms'} or row['predicted'] != 'false':
                continue
            if not row['precursor'] or not row['peaks'] or row['adduct'] not in {'[M+H]+', '[M-H]-'}:
                continue
            for scan in matching.itertuples(index=False):
                ppm = (float(row['precursor']) - scan.precursor_mz) * 1e6 / scan.precursor_mz
                mz = np.asarray(scan.ms2_mzs)
                intens = np.asarray(scan.ms2_normalized_intensities)
                cutoff = (mz < scan.precursor_mz - 1.5) & (intens > 0)
                cosine, matched = profile_score(mz[cutoff], intens[cutoff], row['peaks'], float(row['precursor']))
                observations.append({'spectrum_id': row['spectrum_id'], 'ppm': ppm, 'cosine': cosine,
                                     'matched': matched, 'passes': abs(ppm) <= 10 and cosine >= 0.8 and matched >= 6,
                                     'author': row['author'], 'publication': row['publication'], 'license': row['license']})
        outcomes.append({'name': label['name'], 'mid': mid, 'exact_refs': len(rows[label.truth_metric_key]),
                         'mass': Descriptors.ExactMolWt(Chem.MolFromSmiles(official_smiles)), 'in_base': exists,
                         'outside_both': mid in limited, 'scans': observations})
    return {'queries': len(labels), 'exact': len(outcomes), 'outside_base_and_both': sum(not m['in_base'] and m['outside_both'] for m in outcomes),
            'outside_base_passing': sum(not m['in_base'] and any(s['passes'] for s in m['scans']) for m in outcomes),
            'matches': outcomes}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    assert set(read(HERE / 'freeze.json')['panels']) == set(PANELS)
    key = lru_cache(None)(metric_key)
    RDLogger.DisableLog('rdApp.*')
    references_path = HERE / 'respect_mona.zip'
    assert digest(references_path) == 'c70a77d29d4401c714ddbb735b5e32c4dfad4376897c56d475256584404e3dfe'
    output = HERE / 'respect_results.json'
    if output.is_file():
        previous = read(output)
        if previous['references']['archive_sha256'] == digest(references_path) and set(previous['panels']) == set(PANELS):
            sys.exit(0)
    target_compositions = {heavy_formula(Chem.MolFromSmiles(smi)) for _, source in PANELS.values()
                           for smi in pd.read_json(source / 'labels.json').smiles}
    library, stats = references(references_path, key, target_compositions)
    stats['source'] = 'https://mona.fiehnlab.ucdavis.edu/rest/downloads/retrieve/4141c9d6-b299-4f66-a504-7e7824809f8b'
    save(output, {'references': stats, 'panels': {p: inspect(p, library, key) for p in PANELS}})
