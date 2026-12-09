"""Compare acquisition support using only the public Enveda examples and external panels."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import rdBase

from coverage_trace import INPUTS, MASS_DELTAS, ROOT, sha256


PANELS = {'rypar': ROOT / 'exp03/panel', 'ciead': ROOT / 'exp03/panel/ciead',
          'myco': ROOT / 'exp07/myco_panel'}
FIELDS = ['instrument_type', 'adduct', 'precursor_mz', 'ms2_mzs', 'collision_energy_ev',
          'collision_energy_orig', 'collision_energy_orig_units']
NUMBER = re.compile(r'[-+]?(?:\d*\.\d+|\d+)')


def characterize(frame):
    row = frame.copy()
    row['peaks'] = row.ms2_mzs.map(len)
    row['mass'] = row.precursor_mz - row.adduct.map(MASS_DELTAS)
    row['instrument_family'] = row.instrument_type.str.lower().str.extract('(timstof|orbitrap|qtof)', expand=False)
    row['ev'] = row.collision_energy_ev.map(lambda energy: None if energy is None else
                                           [float(x) for x in np.atleast_1d(energy) if np.isfinite(x)])
    return row


def profile(frame):
    original = frame.collision_energy_orig.fillna('').map(lambda value: [float(x) for x in NUMBER.findall(value)])
    ev = frame.ev.map(lambda x: [] if x is None else x)
    bounds = lambda values: [min(values), max(values)] if values else None
    medians = frame.groupby('molecule_id').peaks.median()
    ions = frame.groupby('molecule_id').adduct.agg(set)
    return {'molecules': frame.molecule_id.nunique(), 'spectra': len(frame),
            'instrument_spectra': frame.instrument_type.value_counts(dropna=False).to_dict(),
            'adduct_spectra': frame.adduct.value_counts().to_dict(),
            'adduct_query_counts': dict(Counter(ion for seen in ions for ion in seen)),
            'protonated_and_deprotonated': int(ions.map(lambda x: {'[M+H]+', '[M-H]-'} <= x).sum()),
            'median_spectra_per_identity': float(frame.groupby('molecule_id').size().median()),
            'median_peaks_all_views': float(medians.median()),
            'median_neutral_target': float(frame.groupby('molecule_id').mass.median().median()),
            'spectra_with_harmonized_energy': int(ev.map(bool).sum()),
            'spectra_with_multiple_harmonized_energies': int(ev.map(len).gt(1).sum()),
            'harmonized_energy_range_ev': bounds([value for cell in ev for value in cell]),
            'original_energy_units': frame.collision_energy_orig_units.fillna('undocumented').value_counts().to_dict(),
            'original_numeric_range_without_conversion': bounds([value for cell in original for value in cell])}


def overlap(examples, comparison, trim=.1):
    peak_and_mass, same_family = set(), set()
    strata = {}
    for adduct, external in comparison.groupby('adduct'):
        low, high = external.peaks.quantile([trim, 1 - trim]).tolist()
        minimum, maximum = external.mass.min(), external.mass.max()
        matches = examples.loc[examples.adduct.eq(adduct) & examples.mass.between(minimum, maximum)
                               & examples.peaks.between(low, high)]
        families = set(external.instrument_family.dropna())
        exact_family = matches.loc[matches.instrument_family.isin(families)]
        peak_and_mass.update(matches.molecule_id)
        same_family.update(exact_family.molecule_id)
        strata[adduct] = {'external_scans': len(external), 'external_peak_quantile_range': [low, high],
                          'external_neutral_measured_range': [minimum, maximum],
                          'enveda_molecules_mass_adduct_peaks': matches.molecule_id.nunique(),
                          'enveda_molecules_also_same_instrument_family': exact_family.molecule_id.nunique()}
    return {'without_instrument': len(peak_and_mass), 'with_instrument': len(same_family), 'strata': strata}, peak_and_mass, same_family


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical-repo', required=True, type=Path)
    args = parser.parse_args()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the official metric environment')
    sys.path.insert(0, str(args.historical_repo / 'tools'))
    from metric_key import metric_key

    path = args.historical_repo / 'data/train.parquet'
    read = pq.read_table(path, columns=['inchikey14', 'normalized_smiles', *FIELDS],
                         filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    read = read.rename(columns={'inchikey14': 'raw_key'})
    read['molecule_id'] = read.normalized_smiles.map({s: metric_key(s) for s in read.normalized_smiles.unique()})
    if read.molecule_id.isna().any():
        raise ValueError('Unscorable label in the public examples')
    examples = characterize(read)
    raw_keys = read.raw_key.unique().tolist()
    other = pq.read_table(path, columns=['inchikey14', 'ingest_lib'],
                          filters=[('ingest_lib', '!=', 'enveda-np-examples'), ('inchikey14', 'in', raw_keys)]).to_pandas()
    raw_to_metric = dict(read[['raw_key', 'molecule_id']].drop_duplicates().itertuples(index=False, name=None))
    other['molecule_id'] = other.inchikey14.map(raw_to_metric)
    np_path = INPUTS / 'natural_products.parquet'
    classification = pd.read_parquet(np_path, columns=['scorer_key', 'np_pathway']).dropna().drop_duplicates()
    categories = classification.groupby('scorer_key').np_pathway.agg(lambda values: ' | '.join(sorted(set(values))))
    def class_counts(keys):
        return categories.reindex(list(keys), fill_value='Sin anotación de vía').value_counts().to_dict()

    result = {'public_source': {'relative_path': 'data/train.parquet', 'file_bytes': path.stat().st_size,
                                'ingest_lib': 'enveda-np-examples', 'rdkit': rdBase.rdkitVersion,
                                'natural_product_class_map_sha256': sha256(np_path)},
              'enveda': {**profile(examples), 'chemical_pathways': class_counts(set(examples.molecule_id))},
              'same_raw_connectivity_in_other_train_sources': {'identities': other.molecule_id.nunique(),
                   'spectra': len(other), 'libraries': other.ingest_lib.value_counts().to_dict()}, 'panels': {}}
    mass_peak_union, strict_union = set(), set()
    for panel, folder in PANELS.items():
        spectra = characterize(pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet', columns=['molecule_id', *FIELDS]))
        labels = pd.read_json(folder / 'labels.json')
        relation, broad, strict = overlap(examples, spectra)
        mass_peak_union.update(broad)
        strict_union.update(strict)
        sensitivity = {}
        for trim in (.05, .25):
            alternative, _, _ = overlap(examples, spectra, trim=trim)
            sensitivity[f'{int(trim * 100)}–{int((1 - trim) * 100)}'] = {
                field: alternative[field] for field in ('without_instrument', 'with_instrument')}
        result['panels'][panel] = {'profile': profile(spectra), 'chemical_pathways': class_counts(labels.truth_metric_key),
                                   'enveda_support_overlap': relation, 'peak_range_sensitivity': sensitivity,
                                   'chemical_pathways_of_shared_enveda': class_counts(strict),
                                   'source': labels.source.value_counts().to_dict()}
    result['any_panel_overlap'] = {'without_instrument': len(mass_peak_union), 'with_instrument': len(strict_union)}
    (ROOT / 'research_wide/enveda_transfer.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
