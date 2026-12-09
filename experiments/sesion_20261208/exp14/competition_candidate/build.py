"""Assemble a private, offline Exp14 candidate from the exact CASMI v1."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'baseline/kaggle_v1'
UPSTREAM = ROOT / 'exp11/upstream_mist'
MIST_REVISION = '48e339be6535546c87ba4f6b81a0f787c2e4ac40'
BASE_SHA = '69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239'
MODEL_SHA = '9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177'
MODEL_MD5 = '3e92179240e3043733627d720f4b7b86'
MODEL_NAME = 'mist_msg_aug.ckpt'
WHEEL_NAME = 'h5py-3.16.0-cp313-cp313-manylinux_2_28_x86_64.whl'
WHEEL_SHA = '9300ad32dea9dfc5171f94d5f6948e159ed93e4701280b0f508773b3f582f402'
SOURCE_NAME = 'casmi26_exp14_inference.zip'
MANIFEST_NAME = 'casmi26_exp14_manifest.json'
DATASET_V1_SHA256 = {
    SOURCE_NAME: 'cb73c9827401d5f57d213e971a4a3014b99114a7054f8c8f3016f03ea4bbc6c7',
    MANIFEST_NAME: '1dbd72342b2103c32e10bf7b13619c8c94c79ab5cd12fe042bfac138f38ff300',
    'CREDITS.md': 'bad1e614b9cdf802b1a4eb3cb84b530b2fa1dd0006040f4e8e4ba83750ada12d',
    'dataset-metadata.json': 'e1796ab60f5b28cd3633e7ab726d9d20b52685159f4a97dee579fc3d2c87d0c1',
    MODEL_NAME: MODEL_SHA,
}
DATASET = 'jarturo/casmi26-exp14-mist-msg-aug'
NOTEBOOK = 'casmi26-0531-exp14-vt50-mist'
MIST_SOURCES = [
    '__init__.py', 'data/atlas.py', 'data/compact.py', 'data/data.py',
    'data/featurizers.py', 'data/input_signal.py', 'data/simulation_utils.py',
    'models/__init__.py', 'models/form_embedders.py', 'models/modules.py',
    'models/scaled_mist.py', 'models/transformer_layer.py', 'utils/__init__.py',
    'utils/chem_utils.py',
]


def digest(path, algo='sha256'):
    with path.open('rb') as handle:
        return file_digest(handle, algo).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def build_dataset(dataset):
    dataset.mkdir(exist_ok=True)
    model = ROOT / 'exp11/models' / MODEL_NAME
    if (digest(model) != MODEL_SHA or digest(model, 'md5') != MODEL_MD5
            or model.stat().st_size != 289222437):
        raise ValueError('Changed public MSG-aug model')
    if (UPSTREAM / '.git/refs/heads/main').read_text().strip() != MIST_REVISION:
        raise ValueError('Changed MIST revision')
    if digest(HERE / 'wheels' / WHEEL_NAME) != WHEEL_SHA:
        raise ValueError('Changed official PyPI h5py wheel')
    sources = {'run_exp14.py': HERE / 'run_exp14.py',
               'metric_key.py': ROOT / 'exp09/runtime/metric_key.py',
               'LICENSE_MIST.md': UPSTREAM / 'LICENSE.md',
               'LICENSES/ms-pred.txt': UPSTREAM / 'LICENSES/ms-pred.txt',
               'CREDITS.md': HERE / 'CREDITS.md',
               WHEEL_NAME: HERE / 'wheels' / WHEEL_NAME}
    for name in MIST_SOURCES:
        sources['mist/' + name] = UPSTREAM / 'src/mist' / name
    with ZipFile(dataset / SOURCE_NAME, 'w') as package:
        for name, path in sorted(sources.items()):
            if name.endswith('.py'):
                compile(path.read_bytes(), name, 'exec')
            package.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    local_model = dataset / MODEL_NAME
    if not local_model.exists() or digest(local_model) != MODEL_SHA:
        copyfile(model, local_model)
    metadata = dict(id=DATASET, title='CASMI26 Exp14 MIST MSG-aug inference', licenses=[dict(name='other')])
    write_json(dataset / 'dataset-metadata.json', metadata)
    copyfile(HERE / 'CREDITS.md', dataset / 'CREDITS.md')
    mounted = {name: digest(dataset / name) for name in (MODEL_NAME, SOURCE_NAME, 'CREDITS.md')}
    manifest = dict(mist_revision=MIST_REVISION, model_md5=MODEL_MD5, mounted_sha256=mounted,
                    source_sha256={name: digest(path) for name, path in sorted(sources.items())},
                    base_notebook_sha256=BASE_SHA)
    write_json(dataset / MANIFEST_NAME, manifest)


def build():
    dataset = HERE / 'dataset'
    if {path.name: digest(path) for path in dataset.iterdir() if path.is_file()} != DATASET_V1_SHA256:
        raise ValueError('Changed Exp14 dataset v1')
    manifest = json.loads((dataset / MANIFEST_NAME).read_bytes())
    source_hashes = manifest['source_sha256']
    if len(source_hashes) != 20:
        raise ValueError('Expected 20 frozen inference members')
    base_meta = json.loads((BASE / 'kernel-metadata.json').read_bytes())
    baseline = (BASE / base_meta['code_file']).read_bytes()
    if sha256(baseline).hexdigest() != BASE_SHA:
        raise ValueError('Changed sanpier v1 notebook')
    notebook = json.loads(baseline)
    mount_checks = {**manifest['mounted_sha256'], MANIFEST_NAME: DATASET_V1_SHA256[MANIFEST_NAME]}
    expected = f'_exp14_mounted = {mount_checks!r}\n_exp14_source_sha256 = {source_hashes!r}\n'
    source = expected + (HERE / 'kaggle_cell.py').read_text(encoding='utf-8')
    compile(source, 'exp14_rerun', 'exec')
    notebook['cells'].append(dict(cell_type='code', id='exp14-vt50-mist', source=source,
                                  execution_count=None, outputs=[], metadata={}))
    output = HERE / 'kernel'
    output.mkdir(exist_ok=True)
    meta = dict(base_meta)
    meta.pop('id_no', None)
    meta.update(id='jarturo/' + NOTEBOOK, title=NOTEBOOK, code_file=NOTEBOOK + '.ipynb',
                is_private=True, enable_internet=False)
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + [DATASET]))
    (output / meta['code_file']).write_text(
        json.dumps(notebook, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    write_json(output / 'kernel-metadata.json', meta)
    assert json.loads((output / meta['code_file']).read_bytes())['cells'][:-1] == json.loads(baseline)['cells']
    print(digest(output / meta['code_file']), output / meta['code_file'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild-dataset', type=Path,
                        help='Recreate the source package in a separate folder')
    args = parser.parse_args()
    if args.rebuild_dataset:
        destination = args.rebuild_dataset.resolve()
        if destination == HERE / 'dataset':
            raise ValueError('The published dataset v1 is immutable')
        build_dataset(destination)
    build()
