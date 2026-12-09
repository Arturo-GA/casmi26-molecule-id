"""Exercise package verification and staging using the built notebook cell."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from build import DATASET_V1_SHA256, HERE, MANIFEST_NAME, NOTEBOOK, SOURCE_NAME, digest, write_json


def rejected(call, message):
    try:
        call()
    except ValueError as error:
        assert str(error) == message, str(error)
    else:
        raise AssertionError('Altered mounted source was accepted')


def check():
    notebook = HERE / 'kernel' / (NOTEBOOK + '.ipynb')
    content = json.loads(notebook.read_bytes())
    last_cell = content['cells'][-1]['source']
    definitions, marker, _ = last_cell.partition('\n_exp14_bundle = _exp14_inputs()')
    assert marker
    scope = {}
    exec(compile(definitions, 'exp14_notebook_loader', 'exec'), scope)
    locate, stage = scope['_exp14_inputs'], scope['_exp14_stage']
    hashes = scope['_exp14_source_sha256']
    assert len(hashes) == 20
    dataset = HERE / 'dataset'
    before = {path.name: digest(path) for path in dataset.iterdir() if path.is_file()}
    assert before == DATASET_V1_SHA256
    with TemporaryDirectory(dir=HERE) as folder:
        work = Path(folder)
        input_root = work / 'kaggle/input'
        mounted = input_root / 'datasets/jarturo/casmi26-exp14-mist-msg-aug'
        mounted.mkdir(parents=True)
        for name in ('mist_msg_aug.ckpt', MANIFEST_NAME, 'CREDITS.md'):
            copyfile(dataset / name, mounted / name)
        expanded = mounted / SOURCE_NAME.removesuffix('.zip')
        with ZipFile(dataset / SOURCE_NAME) as archive:
            archive.extractall(expanded)
        assert locate(input_root) == mounted
        scratch = work / 'scratch'
        scratch.mkdir()
        expanded_files = stage(mounted, scratch)
        assert {path.relative_to(expanded_files).as_posix(): digest(path)
                for path in expanded_files.rglob('*') if path.is_file()} == hashes

        corrupted = expanded / 'mist/models/scaled_mist.py'
        corrupted.write_bytes(corrupted.read_bytes() + b'\n# Simulated corruption\n')
        expected = 'Inference file failed integrity check: mist/models/scaled_mist.py'
        rejected(lambda: locate(input_root), expected)
        scratch = work / 'altered'
        scratch.mkdir()
        rejected(lambda: stage(mounted, scratch), expected)
        moved = work / 'unmounted'
        expanded.rename(moved)

        copyfile(dataset / SOURCE_NAME, mounted / SOURCE_NAME)
        assert locate(input_root) == mounted
        scratch = work / 'archive'
        scratch.mkdir()
        zip_files = stage(mounted, scratch)
        assert {path.relative_to(zip_files).as_posix(): digest(path)
                for path in zip_files.rglob('*') if path.is_file()} == hashes

    assert {path.name: digest(path) for path in dataset.iterdir() if path.is_file()} == before
    receipt = dict(notebook_sha256=digest(notebook), dataset_v1_unchanged=True,
                   pinned_source_files=len(hashes), kaggle_expanded_layout=True, original_zip_layout=True,
                   corrupted_member_rejected_before_execution=True, corrupted_stage_rejected=True)
    write_json(HERE / 'mount_parity.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    check()
