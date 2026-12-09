"""Describe measured precursor error against each panel's labels after the replay is frozen."""

import pandas as pd

from run import ADDUCT, HERE, PANELS, ROOT, digest, neutral_views, profile, props, read, save, signed_ppm


def main():
    frozen = read(HERE / 'freeze.json')
    assert all(digest(HERE / path) == h for path, h in frozen['outputs'].items())
    output = {}
    for panel, (folder, _) in PANELS.items():
        path = ROOT / folder / 'blind/casmi_blind_panel.parquet'
        labels_path = ROOT / folder / 'labels.json'
        assert digest(path) == frozen['inputs'][path.relative_to(ROOT).as_posix()]
        scans = pd.read_parquet(path, columns=['molecule_id', 'instrument_type', 'adduct', 'precursor_mz'])
        labels = pd.read_json(labels_path).set_index('molecule_id')
        views = neutral_views(scans)
        views['exact'] = views.molecule_id.map(labels.smiles.map(lambda smiles: props(smiles)[0]))
        assert views.exact.notna().all()
        views['ppm'] = signed_ppm(views.exact, views.neutral)
        by_adduct = {f'{inst} {adduct}': {'identities': group.molecule_id.nunique(), **profile(group.ppm)}
                     for (inst, adduct), group in views.groupby(['instrument_type', 'adduct'])}
        per_identity = views.groupby('molecule_id').agg(neutral=('neutral', 'median'), exact=('exact', 'first'))
        output[panel] = {'labels_sha256': digest(labels_path),
                         'unsupported_adduct_counts': scans.loc[~scans.adduct.isin(ADDUCT), 'adduct'].value_counts().to_dict(),
                         'instrument_counts': scans.instrument_type.value_counts().to_dict(),
                         'per_identity': profile(signed_ppm(per_identity.exact, per_identity.neutral)),
                         'per_scan': profile(views.ppm), 'instrument_adduct': by_adduct}
    save(HERE / 'transport.json', output)


if __name__ == '__main__':
    main()
