"""Append one offline FRNet cell to the unmodified genuine .531 notebook."""

import ast
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'baseline/kaggle_v1'
FRNET = next((ROOT / 'research_wide/leaders_1208/r23').glob('*.ipynb'))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def functions():
    cells = read(FRNET)['cells']
    raw = ''.join(cells[35]['source'])
    fragment = raw[:raw.index('_f3_audit = dict')]
    source = ''.join(cells[41]['source'])
    head = ast.parse(source)
    keep = {'knowledge', 'candidate_matrix', 'apply', 'promote', 'head_from_views'}
    exact_functions = [ast.get_source_segment(source, node) for node in head.body
                       if isinstance(node, ast.FunctionDef) and node.name in keep]
    assert len(exact_functions) == len(keep)
    cfg = next(ast.literal_eval(node.value.args[0]) for node in head.body if isinstance(node, ast.Assign)
               and isinstance(node.targets[0], ast.Name) and node.targets[0].id == '_nh')
    return fragment + '\n\n' + '\n\n'.join(exact_functions), cfg


def package():
    upstream = read(SOURCE / 'kernel-metadata.json')
    original = (SOURCE / upstream['code_file']).read_bytes()
    nb = json.loads(original)
    assert len(nb['cells']) == 41
    code, cfg = functions()
    base_decoded = (SOURCE / 'source_decoded/cell_20.py').read_text(encoding='utf-8')
    for name in ('_F3_PIN', '_F3_MODELS'):
        def value(source):
            return next(ast.literal_eval(node.value) for node in ast.parse(source).body if isinstance(node, ast.Assign)
                        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name)
        assert value(code) == value(base_decoded)
    assert {'taeyangg4/casmi26-fr3to25-clean', 'dmitriigluzdov/casmi26-natural-product-knowledge-table'} <= set(upstream['dataset_sources'])
    metric = (ROOT / 'exp01/competition_candidate/runtime/metric_key.py').read_text(encoding='utf-8')
    for name, part in {'exact': code, 'policy': (HERE/'policy.py').read_text(encoding='utf-8'), 'metric': metric}.items():
        compile(part, name, 'exec')
    cell = '\n'.join((f'_FH_SCORING_SOURCE = {code!r}', f'_FH_CONFIG = {cfg!r}',
                      f'_FH_METRIC_SOURCE = {metric!r}', f'_FH_POLICY_SOURCE = {(HERE / "policy.py").read_text(encoding="utf-8")!r}',
                      (HERE / 'adapter.py').read_text(encoding='utf-8')))
    compile(cell, 'exp53-frnet', 'exec')
    nb['cells'].append({'cell_type': 'code', 'id': 'exp53-frnet-native', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell})
    kab = HERE / 'kernel'
    kab.mkdir(exist_ok=True)
    copied = dict(upstream, id='jarturo/casmi26-exp53-frnet-native', title='CASMI26 0.531 + native FRNet head',
                  code_file='casmi26-exp53-frnet-native.ipynb', is_private=True, docker_image_pinning_type='original')
    copied.pop('id_no', None)
    rendered = json.dumps(nb, ensure_ascii=False, separators=(',', ':')).encode()
    (kab / copied['code_file']).write_bytes(rendered)
    metadata = (json.dumps(copied, indent=2) + '\n').encode()
    (kab / 'kernel-metadata.json').write_bytes(metadata)
    seal = {'upstream': upstream['id'], 'original_sha256': sha(original), 'original_cells_preserved': 41,
            'source_frnet_nb_sha256': sha(FRNET.read_bytes()), 'candidate_sha256': sha(rendered), 'metadata_sha256': sha(metadata),
            'new_dataset_sources': [], 'code': {p: sha((HERE/p).read_bytes()) for p in ('adapter.py', 'policy.py', 'build.py', 'PROTOCOL.md')}}
    (HERE / 'package_freeze.json').write_text(json.dumps(seal, indent=2) + '\n', encoding='utf-8')
    print(seal)


if __name__ == '__main__':
    package()
