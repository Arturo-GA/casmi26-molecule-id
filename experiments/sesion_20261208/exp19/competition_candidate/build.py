"""Append the exact full-window selective Exp19 runtime to public sanpier v1."""

import ast
import argparse
from hashlib import file_digest
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = HERE.parent
NOTEBOOK = 'casmi26-0531-exp19-fresh-ice-isdb'
BASE_SHA = '69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239'
MASS_SHIM_SHA = 'c115f79ba68c9bbb284d0c2ecd9b92f2555304efa41e6a7ad0caa065f47b2eb9'
NEW_DATASETS = ['jarturo/casmi26-parent-sim', 'jarturo/casmi26-isdb-lotus-v5-index']


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def source(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Source changed: {path.relative_to(ROOT)}')
    return path.read_text(encoding='utf-8')


def runtime_modules():
    inference = json.loads((EXP / 'run/inference_freeze.json').read_bytes())
    blinded = json.loads((EXP / 'run/blind/prediction_freeze.json').read_bytes())
    plan = json.loads((EXP / 'run/analysis_freeze.json').read_bytes())
    functions = ('build_fresh_catalogue', 'rank_source', 'by_identity', 'leaders')
    scorer = source(EXP / 'score_blind.py', blinded['scoring_sha256'])
    methods = {node.name: ast.get_source_segment(scorer, node) for node in ast.parse(scorer).body
               if isinstance(node, ast.FunctionDef) and node.name in functions}
    if set(methods) != set(functions):
        raise ValueError('Cannot recover the frozen scoring functions')
    core = (HERE / 'runtime.py').read_text(encoding='utf-8')
    before, marker, after = core.partition('\nif __name__ == "__main__":')
    if not marker:
        raise ValueError('Runtime entry point missing')
    merged = '\n\n'.join([before, *[methods[name] for name in functions], marker + after])
    modules = {'runtime.py': merged}
    for name in ('sim_core.py', 'run.py', 'simulate.py', 'metric_key.py'):
        label = 'exp09/runtime/' + name
        expected = (inference['files'] | plan['files'])[label]
        modules[name] = source(ROOT / label, expected)
    shim = ROOT / 'exp17/competition_candidate/runtime/casmi26_retrieval.py'
    modules[shim.name] = source(shim, MASS_SHIM_SHA)
    return modules


def build(with_tail):
    upstream = ROOT / 'baseline/kaggle_v1'
    meta = json.loads((upstream / 'kernel-metadata.json').read_bytes())
    original = upstream / meta['code_file']
    if digest(original) != BASE_SHA:
        raise ValueError('Published version 1 changed')
    notebook = json.loads(original.read_bytes())
    before = notebook['cells'][:]
    modules = runtime_modules()
    for name, body in modules.items():
        compile(body, name, 'exec')
    index = json.loads((ROOT / 'exp01/competition_candidate/isdb_manifest.json').read_bytes())
    metadata_paths = ('par_mass.npy', 'par_off.npy', 'par_smiles.json')
    icedir = ROOT / 'exp01/data/ice'
    historical = json.loads((icedir / 'BUILD.json').read_bytes())['sha256']
    structures = {name: historical[name] for name in metadata_paths}
    if any(digest(icedir / n) != value for n, value in structures.items()):
        raise ValueError('Historical parent metadata changed after experiment freeze')
    index_hashes = {k: v for k, v in index['index_sha256'].items() if not k.endswith('/complete.json')}
    constants = dict(_fresh_modules=modules, _fresh_index_sha256=index['sha256'], _fresh_isdb_hashes=index_hashes,
                     _fresh_structure_hashes=structures, _fresh_with_tail=with_tail)
    added = '\n'.join(f'{name} = {value!r}' for name, value in constants.items()) + '\n'
    added += (HERE / 'kaggle_cell.py').read_text(encoding='utf-8')
    compile(added, 'exp19_kaggle_cell.py', 'exec')
    notebook['cells'].append(dict(cell_type='code', id='exp19-fresh-ice-isdb', source=added,
                                  execution_count=None, outputs=[], metadata={}))
    name = NOTEBOOK + '-tail' if with_tail else NOTEBOOK
    out = HERE / ('kernel_head_tail' if with_tail else 'kernel')
    out.mkdir(exist_ok=True)
    meta.pop('id_no', None)
    meta.update(id='jarturo/' + name, title=name, is_private=True, enable_internet=False,
                code_file=name + '.ipynb')
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + NEW_DATASETS))
    target = out / meta['code_file']
    target.write_text(json.dumps(notebook, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    if json.loads(target.read_bytes())['cells'][:-1] != before:
        raise ValueError('Pre-existing notebook cells changed')
    receipt = dict(upstream='sanpier/casmi26-lb-0-531-neural-rank-1-swap/1', upstream_sha256=BASE_SHA,
                   notebook_sha256=digest(target), metadata_sha256=digest(out / 'kernel-metadata.json'),
                   baseline_cells=len(before), appended_cells=1, with_tail=with_tail, parent_metadata_sha256=structures,
                   isdb_sha256=index['sha256'], new_datasets=NEW_DATASETS)
    receipt_name = 'build_receipt_head_tail.json' if with_tail else 'build_receipt.json'
    (HERE / receipt_name).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(target, receipt['notebook_sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tail', action='store_true')
    build(parser.parse_args().tail)
