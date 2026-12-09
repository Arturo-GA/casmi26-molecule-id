"""Append the offline MIST + ISDB agreement and smoke to sanpier's exact v1."""
from hashlib import file_digest, sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'baseline/kaggle_v1'
MIST = ROOT / 'exp14/competition_candidate'
BASE_SHA = '69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239'
MIST_CELL_SHA = '8b8a3d431c9235feaa4aaba0eba50c1caf39edfb29f7f4ed8c4eeb3786eb0974'
MIST_MANIFEST_SHA = '1dbd72342b2103c32e10bf7b13619c8c94c79ab5cd12fe042bfac138f38ff300'
MASS_SHIM_SHA = 'c115f79ba68c9bbb284d0c2ecd9b92f2555304efa41e6a7ad0caa065f47b2eb9'
HISTORICAL_MANIFEST_SHA = '0688c7e36d5f44c99e4e0687827766dff37f6dbb1e23461733d96b0173316bfc'
NOTEBOOK = 'casmi26-0531-mist-isdb-two-vote'
DATASETS = ['jarturo/casmi26-parent-sim', 'jarturo/casmi26-isdb-lotus-v5-index',
            'jarturo/casmi26-exp14-mist-msg-aug']


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def require(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Unexpected input: {path}')


def generate():
    reference_meta = json.loads((BASE / 'kernel-metadata.json').read_bytes())
    baseline_path = BASE / reference_meta['code_file']
    require(baseline_path, BASE_SHA)
    notebook = json.loads(baseline_path.read_bytes())
    upstream_cells = notebook['cells'][:]

    manifest_path = MIST / 'dataset/casmi26_exp14_manifest.json'
    mount_code = MIST / 'kaggle_cell.py'
    require(manifest_path, MIST_MANIFEST_SHA)
    require(mount_code, MIST_CELL_SHA)
    mist = json.loads(manifest_path.read_bytes())
    mount_constants = dict(_exp14_mounted={**mist['mounted_sha256'], manifest_path.name: MIST_MANIFEST_SHA},
                           _exp14_source_sha256=mist['source_sha256'])
    loader, marker, _ = mount_code.read_text(encoding='utf-8').partition('\ndef _exp14_run(')
    if not marker or len(mist['source_sha256']) != 20:
        raise ValueError('Unexpected MIST archive loader')

    frozen = json.loads((ROOT / 'exp09/design_freeze.json').read_bytes())
    index_manifest = ROOT / 'exp01/competition_candidate/isdb_manifest.json'
    require(index_manifest, frozen[index_manifest.relative_to(ROOT).as_posix()])
    index = json.loads(index_manifest.read_bytes())
    historical_path = ROOT / 'exp01/data/ice/BUILD.json'
    require(historical_path, HISTORICAL_MANIFEST_SHA)
    historical = json.loads(historical_path.read_bytes())
    required_lotus = ('mass.npy', 'offset.npy', 'mz.npy', 'weight.npy', 'identities.parquet')
    lotus = {name: sha for name, sha in index['index_sha256'].items() if name.split('/')[-1] in required_lotus}
    if len(lotus) != 2 * len(required_lotus):
        raise ValueError('Incomplete ISDB windows')
    historical = {name: sha for name, sha in historical['sha256'].items()
                  if name in ('par_mass.npy', 'par_off.npy', 'par_mz.npy', 'par_w.npy', 'par_smiles.json')}
    if len(historical) != 5:
        raise ValueError('Incomplete historical ICE windows')
    sources = {}
    tracked = {}
    source_names = {'sim_core.py':'sim_core.py', 'metric_key.py':'metric_key.py',
                    'casmi26_retrieval.py':None, 'consensus_runtime.py':None, 'two_vote.py':None}
    for name, equivalent in source_names.items():
        path = HERE / 'runtime' / name
        if equivalent:
            require(path, frozen['exp09/runtime/' + equivalent])
        if name == 'casmi26_retrieval.py':
            require(path, MASS_SHIM_SHA)
        tracked[name] = digest(path)
        if name == 'metric_key.py':
            if mist['source_sha256'][name] != tracked[name]:
                raise ValueError('Metric identity differs between the two adapters')
            continue
        sources[name] = path.read_text(encoding='utf-8')
        compile(sources[name], name, 'exec')

    constants = dict(**mount_constants, _exp17_modules=sources,
                     _exp17_isdb_sha=index['sha256'], _exp17_isdb_members=lotus,
                     _exp17_historical_ice=historical)
    added = '\n'.join(f'{name} = {value!r}' for name, value in constants.items()) + '\n'
    added += loader + '\n\n' + (HERE / 'kaggle_cell.py').read_text(encoding='utf-8')
    compile(added, 'exp17_kaggle_cell', 'exec')
    notebook['cells'].append(dict(cell_type='code', id='mist-isdb-two-vote', source=added,
                                  execution_count=None, outputs=[], metadata={}))
    out = HERE / 'kernel'
    out.mkdir(exist_ok=True)
    metadata = dict(reference_meta)
    metadata.pop('id_no', None)
    metadata.update(id='jarturo/' + NOTEBOOK, title=NOTEBOOK, code_file=NOTEBOOK + '.ipynb',
                    is_private=True, enable_internet=False)
    metadata['dataset_sources'] = list(dict.fromkeys(reference_meta['dataset_sources'] + DATASETS))
    notebook_file = out / metadata['code_file']
    notebook_file.write_text(json.dumps(notebook, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    assert json.loads(notebook_file.read_bytes())['cells'][:-1] == upstream_cells
    receipt = dict(notebook_sha256=digest(notebook_file), baseline_sha256=BASE_SHA, original_cells=len(upstream_cells),
                   appended_cells=1, new_datasets=DATASETS, modules_sha256=tracked, isdb_sha256=index['sha256'],
                   historical_ice_sha256=historical, mist_sha256=mist['mounted_sha256'])
    (HERE / 'build_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(notebook_file, receipt['notebook_sha256'], flush=True)


if __name__ == '__main__':
    generate()
