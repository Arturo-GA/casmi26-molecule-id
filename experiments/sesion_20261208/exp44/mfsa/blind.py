"""Project verified sodium acquisitions to local query files without voucher labels."""

from collections import Counter
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parent))
from census import EXP29, HERE, digest, read, write


def make_query_file(windows, requested, destination, schema):
    selected = [row for row in windows if row['selected_voucher'] or requested == 'all_verified_vouchers']
    selected.sort(key=lambda row: (row['molecule_id'], not row['selected_voucher']))
    ordinals = Counter()
    records = []
    for row in selected:
        mid = row['molecule_id']
        ordinals[mid] += 1
        energy = ' '.join(value for value in ('HCD', row['original_ce'], row['original_ce_unit']) if value)
        records.append(dict(
            molecule_id=mid, spectrum_id=f'{mid}_Na{ordinals[mid]:03d}',
            ms2_mzs=row['ms2_mzs'], ms2_normalized_intensities=row['ms2_normalized_intensities'],
            base_peak_intensity=row['base_peak_intensity'], adduct='[M+Na]+', ionization_mode='positive',
            precursor_mz=row['precursor_mz'], collision_energy_ev=None, collision_energy_orig=energy,
            collision_energy_orig_units=row['original_ce_unit'], instrument_type='Thermo Scientific Q Exactive Orbitrap',
        ))
    table = pa.Table.from_pylist(records, schema=schema)
    if destination.exists():
        if not pq.read_table(destination).equals(table):
            raise ValueError(f'Frozen projection differs for {requested}')
    else:
        pq.write_table(table, destination, compression='zstd')
    return dict(sha256=digest(destination), molecules=len(ordinals), spectra=len(records),
                by_adduct={'[M+Na]+': len(records)}, true_structures_included=False)


def main():
    receipt = read(HERE/'census.json')
    path = HERE/'sodium_windows.json'
    if receipt['missing'] or digest(path) != receipt['sodium_windows_sha256']:
        raise ValueError('Use the complete verified sodium acquisition inventory')
    source=EXP29/'blind/casmi_blind_panel.parquet'
    if digest(source) != read(HERE/'source_plan.json')['exp29_query_sha256']:
        raise ValueError('Original query panel changed')
    windows = read(path)
    schema = pq.read_schema(source).remove_metadata()
    folder = HERE/'blind'
    folder.mkdir(exist_ok=True)
    results = {}
    for name in ('selected_vouchers', 'all_verified_vouchers'):
        results[name] = make_query_file(windows, name, folder/f'{name}.parquet', schema)
    write(folder/'manifest.json', dict(base_mfsa_query_sha256=digest(source),
                                     sodium_census_sha256=digest(HERE/'census.json'),
                                     experiment_outputs=results))
    print(results, flush=True)


if __name__ == '__main__':
    main()
