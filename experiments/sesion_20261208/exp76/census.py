"""Count public MAGMa annotations and freeze a small, ion-stratified HDF5 audit."""

from hashlib import blake2b, file_digest
import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
IONS = ('[M+H]+', '[M-H]-', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M+Cl]-', '[M+CH2O2-H]-')


def sha(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def stable(text):
    return blake2b(text.encode(), digest_size=8).hexdigest()


def main():
    receipt = json.loads((HERE / 'status_download_receipt.json').read_bytes())
    totals, sample, combined_status, owners = {}, [], [], set()
    for part in (1, 2, 3):
        path = HERE / f'part{part}_row_status.csv'
        assert sha(path) == receipt[str(part)]['row_status.csv']['sha256']
        status = pd.read_csv(path, usecols=['source_row_index','spec','ionization','inchikey14','status',
                                           'annotation_entries','ce_missing','error','collision_energy_ev'])
        expected = json.loads((HERE / f'part{part}_summary.json').read_bytes())
        assert len(status) == expected['input_rows'] == 634902
        assert status['status'].value_counts().to_dict() == expected['row_status_counts']
        assert int(status['annotation_entries'].sum()) == expected['annotation_entries']
        assert not (owners & set(status['inchikey14']))
        owners.update(set(status['inchikey14']))
        combined_status.append(status[['ionization', 'status', 'annotation_entries', 'inchikey14']])
        stats = status.groupby(['ionization', 'status'], dropna=False).agg(
            spectra=('spec','size'), identities=('inchikey14','nunique'), entries=('annotation_entries','sum'),
            rows_gt1=('annotation_entries', lambda x: int((x > 1).sum())),
        ).reset_index()
        totals[part] = stats.fillna('').to_dict(orient='records')
        eligible = status[status['status'].eq('ok') & status['ionization'].isin(IONS)]
        for ion, group in eligible.groupby('ionization'):
            smallest = group.sort_values(['annotation_entries','spec']).iloc[0]
            largest = group.sort_values(['annotation_entries','spec'], ascending=[False, True]).iloc[0]
            potential = group.sort_values('spec').iloc[:500].copy()
            potential['order'] = potential['spec'].map(lambda ident: stable('exp76:'+ident))
            records = pd.DataFrame([smallest, largest, *[v for _, v in potential.sort_values('order').iloc[:2].iterrows()]])
            keep = ['spec','source_row_index','ionization','inchikey14','status','annotation_entries',
                    'ce_missing','collision_energy_ev']
            for row in records.drop_duplicates('spec')[keep].fillna('null').to_dict(orient='records'):
                sample.append({'part': part, **row})
    all_status = pd.concat(combined_status, ignore_index=True)
    counts = all_status.groupby(['ionization','status'], dropna=False).agg(
        spectra=('annotation_entries','size'), identities=('inchikey14','nunique'), entries=('annotation_entries','sum'),
        rows_gt1=('annotation_entries', lambda x: int((x > 1).sum())),
    ).reset_index()
    save(HERE / 'census.json', {'partitions': totals, 'aggregate': counts.fillna('').to_dict(orient='records'),
                               'samples': len(sample), 'row_status_sha256': sha(HERE / 'status_download_receipt.json')})
    save(HERE / 'sample_requests.json', sample)
    print(counts.to_string(index=False))


if __name__ == '__main__':
    main()
