"""Count identity overlap and usable spectra without fitting or ranking a model."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from scipy.io import loadmat


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANELS = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel', 'mfsa': 'exp29'}
BASELINES = {'rypar': 'exp03/base531/results', 'ciead': 'exp03/base531/ciead/results', 'myco': 'exp07/base531/results'}
SUPPORTED = {'[M+H]+', '[M+H-H2O]+', '[M+K]+', '[M+Na]+'}
KEY = re.compile(r'^[A-Z]{14}$')


def read_json(path):
    return json.loads(path.read_bytes())


def smiles_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else ''


def overlap(keys, historical, official):
    keys = set(filter(KEY.fullmatch, keys))
    return {'unique_raw_ik14': len(keys), 'in_historical_gnps': len(keys & historical),
            'in_official_train': len(keys & official), 'outside_both': len(keys - historical - official)}


def panel_audit(name, folder, historical, official):
    blind = folder / 'blind/casmi_blind_panel.parquet'
    labels = read_json(folder / 'labels.json')
    truth = {row['molecule_id']: row['query_raw_key'] for row in labels}
    table = pq.read_table(blind, columns=['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'ms2_mzs'])
    views = table.to_pylist()
    allowed = [row for row in views if row['adduct'] in SUPPORTED and row['ms2_mzs']]
    ids = {row['molecule_id'] for row in views}
    assert ids == set(truth)
    res = {'queries': len(ids), 'views': len(views), 'adducts': Counter(row['adduct'] for row in views),
           'native_allowed_queries': len({row['molecule_id'] for row in allowed}),
           'native_allowed_views': len(allowed), 'positive_views': sum(row['ionization_mode'].lower() == 'positive' for row in views),
           'truth_overlap': overlap(truth.values(), historical, official)}
    ice = ROOT / 'exp42/ice' / f'{name}_groups.jsonl'
    if ice.exists():
        groups = [json.loads(row) for row in ice.read_bytes().splitlines()]
        options = [candidate for row in groups for candidate in row['group']]
        res['exp38_evidence_in_exp42'] = {'candidate_rows': len(options), 'groups': len(groups),
                                        'nonempty_groups': sum(bool(row['group']) for row in groups),
                                        **overlap((smiles_key(c['smiles']) for c in options), historical, official)}
    if name == 'rypar':
        with (ROOT / 'exp36/rypar_pairs.csv').open(encoding='utf-8', newline='') as handle:
            rows = [row for row in csv.DictReader(handle) if row['novel_truth'] in {'1', 'True'}
                    and row['comparator'] == 'base' and row['arm'] == 'real']
        res['exp36_exact_generated_novel_overlap'] = overlap((truth[row['molecule_id']] for row in rows), historical, official)
        res['exp36_outside_baseline_novel_truth_overlap'] = overlap(
            (truth[row['molecule_id']] for row in rows if row['original_rank'] == '0'), historical, official)
    if name in BASELINES:
        replay = ROOT / BASELINES[name] / 'replay_ranked.csv'
        with replay.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        assert {row['molecule_id'] for row in rows} == ids
        candidates = [smiles for row in rows for smiles in row['smiles'].split(';') if smiles]
        res['baseline_window'] = {'candidate_rows': len(candidates),
                                  **overlap((smiles_key(s) for s in candidates), historical, official)}
        fresh = read_json(ROOT / 'exp19/results' / name / 'summary.json')['analysis']['full']['fresh']
        res['exp19_reference'] = {field: fresh[field] for field in ('original_hits', 'final_top1', 'rescued',
                                                                  'lost', 'delta_mrr', 'exact_agreements')}
    return res


def main(train):
    RDLogger.DisableLog('rdApp.*')
    data = HERE / 'data'
    mat = loadmat(data / 'data_GNPS.mat', variable_names=('inchi',), simplify_cells=True)
    raw_keys = [Chem.InchiToInchiKey(inchi)[:14] for inchi in mat['inchi']]
    historical = set(filter(KEY.fullmatch, raw_keys))
    with (data / 'spectra.txt').open(encoding='utf-8', errors='replace') as handle:
        source = list(csv.DictReader(handle, delimiter='\t'))
    associated_keys = [Chem.InchiToInchiKey(row['INCHI'])[:14] for row in source]
    official = set(pq.read_table(train, columns=['inchikey14'])['inchikey14'].unique().to_pylist())
    archive = read_json(data / 'inventory.json')
    mats = [row for row in archive if row['path'].startswith('data/input_kernels/') and row['path'].endswith('.txt')]
    spectral_ext = {'.ms', '.mgf', '.msp', '.mzml', '.mzxml', '.npy', '.npz', '.bin'}
    with ZipFile(HERE / 'nplinker-2021.zip') as z:
        nplinker_paths = z.namelist()
    out = {
        'coverage_of_archived_model_for_new_query_rows': 0,
        'historical': {'mat_rows': len(raw_keys), 'spectra_rows': len(source),
                       'valid_mat_keys': sum(bool(KEY.fullmatch(k)) for k in raw_keys),
                       'rowwise_key_agreement': sum(a == b for a, b in zip(raw_keys, associated_keys)),
                       'gnps_accessions': len({row['SPECTRUM_ID'] for row in source}),
                       'keys': len(historical), 'keys_in_official_train': len(historical & official),
                       'official_train_rows': pq.ParquetFile(train).metadata.num_rows},
        'archive': {'members': len(archive), 'matrices': len(mats),
                    'matrices_total_zipped_bytes': sum(x['compressed'] for x in mats),
                    'matrices_total_uncompressed_bytes': sum(x['bytes'] for x in mats),
                    'spectral_artifacts': [x['path'] for x in archive if Path(x['path']).suffix.lower() in spectral_ext],
                    'nplinker_members': len(nplinker_paths),
                    'nplinker_iokr_assets': [p for p in nplinker_paths if 'iokr' in p.lower() and
                                             (Path(p).suffix.lower() in spectral_ext or '/SPEC/' in p)],
                    'nplinker_zip_md5': hashlib.md5((HERE / 'nplinker-2021.zip').read_bytes()).hexdigest()},
        'panels': {name: panel_audit(name, ROOT / path, historical, official) for name, path in PANELS.items()},
    }
    allowed_views = sum(panel['native_allowed_views'] for panel in out['panels'].values())
    refs = len(raw_keys)
    out['cpu_scale'] = {'float64_single_gram_MiB': refs ** 2 * 8 / 2 ** 20,
                        'all_24_dense_grams_GiB': 24 * refs ** 2 * 8 / 2 ** 30,
                        'npLinker_view_reference_pairs': refs * allowed_views,
                        'npLinker_unordered_train_pairs_incl_diagonal': refs * (refs + 1) // 2}
    (HERE / 'preflight.json').write_text(json.dumps(out, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    main(parser.parse_args().train)
