"""Derive the tail-only Exp19 notebook from the verified kernel_head_tail_v2.

Only two things change relative to v2:
  * runtime.py (embedded): new --no-head flag; promote() ignores head proposals.
  * the appended cell passes --tail --no-head.
Every other cell, module, dataset source, accelerator and image stays as in v2.
"""
import ast
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / 'competition_candidate' / 'kernel_head_tail_v2'
SLUG = 'casmi26-0531-exp19-tail-only'
OUT = HERE / 'kernel_tail_only'

RUNTIME_EDITS = [
    ('def promote(base, proposals, tail_groups):\n    final = base.copy()',
     'def promote(base, proposals, tail_groups, no_head=False):\n    if no_head:\n        proposals = {}\n'
     '    final = base.copy()'),
    ('    after, changes = promote(base, proposals, tails)',
     '    after, changes = promote(base, proposals, tails, args.no_head)'),
    ('               changed=len(changes), with_tail=args.tail, heads_changed=',
     '               changed=len(changes), with_tail=args.tail, no_head=args.no_head,\n'
     '               head_proposals_ignored=len(proposals) if args.no_head else 0, heads_changed='),
    ('    parser.add_argument("--tail", action="store_true")\n    arguments',
     '    parser.add_argument("--tail", action="store_true")\n'
     '    parser.add_argument("--no-head", action="store_true",\n'
     '                        help="ignore head proposals; only tail additions may change a list")\n    arguments'),
]
CELL_EDIT = ("            args.append('--tail')", "            args.extend(['--tail', '--no-head'])")


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected exactly one occurrence of: {old[:60]!r}')
    return text.replace(old, new)


def main():
    meta = json.loads((V2 / 'kernel-metadata.json').read_bytes())
    nb_path = V2 / meta['code_file']
    nb = json.loads(nb_path.read_bytes())
    cell = nb['cells'][-1]
    src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == '_fresh_modules')
    modules = ast.literal_eval(node.value)
    old_line = src.split('\n')[node.lineno - 1]
    if not old_line.startswith('_fresh_modules = ') or node.end_lineno != node.lineno:
        raise ValueError('unexpected _fresh_modules layout')
    runtime = modules['runtime.py']
    for old, new in RUNTIME_EDITS:
        runtime = once(runtime, old, new)
    compile(runtime, 'runtime.py', 'exec')
    modules['runtime.py'] = runtime
    lines = src.split('\n')
    lines[node.lineno - 1] = f'_fresh_modules = {modules!r}'
    new_src = once('\n'.join(lines), *CELL_EDIT)
    compile(new_src, 'exp19_tail_only_cell.py', 'exec')
    before = [json.dumps(c, sort_keys=True) for c in nb['cells'][:-1]]
    cell['source'] = new_src
    if [json.dumps(c, sort_keys=True) for c in nb['cells'][:-1]] != before:
        raise ValueError('earlier cells changed')
    OUT.mkdir(exist_ok=True)
    meta.pop('id_no', None)
    meta.update(id='jarturo/' + SLUG, title=SLUG, code_file=SLUG + '.ipynb', is_private=True,
                enable_internet=False, enable_gpu=True, machine_shape='NvidiaTeslaT4')
    target = OUT / meta['code_file']
    target.write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    (HERE / 'tail_only_runtime.py').write_text(runtime, encoding='utf-8')
    receipt = dict(parent='kernel_head_tail_v2', parent_notebook_sha256=sha256(nb_path.read_bytes()).hexdigest(),
                   notebook_sha256=sha256(target.read_bytes()).hexdigest(), slug=meta['id'],
                   runtime_edits=len(RUNTIME_EDITS), cell_edits=1, dataset_sources=meta['dataset_sources'],
                   kernel_sources=meta['kernel_sources'], machine_shape=meta['machine_shape'],
                   docker_image=meta.get('docker_image'))
    (HERE / 'build_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=1))


if __name__ == '__main__':
    main()
