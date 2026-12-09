"""Exp84: derive the arm-1 notebook (FRNet head + Exp19 tail) from the sealed Exp64 notebook.

Only the embedded merge_votes.py module changes (ICEBERG+ISDB heads ignored) and the receipt name.
All 41 native cells, the FRNet collector, the compact bank runner, datasets and accelerator stay.
"""
import ast
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent/'exp64/competition_candidate/kernel'
SEALED = '9002839f0d98cf944f9e5fd0821fe51fb3591e4d82a2330764ad8f9d3f53d120'
SLUG = 'casmi26-0531-frnet-exp19tail'


def main():
    meta = json.loads((SRC/'kernel-metadata.json').read_bytes())
    nb_path = SRC/meta['code_file']
    if sha256(nb_path.read_bytes()).hexdigest() != SEALED:
        raise ValueError('Exp64 notebook differs from its sealed version')
    nb = json.loads(nb_path.read_bytes())
    cell = nb['cells'][-1]
    src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
    first, _, rest = src.partition('\n')
    if not first.startswith('_fresh_modules = '):
        raise ValueError('unexpected first line')
    modules = ast.literal_eval(first[len('_fresh_modules = '):])
    old = modules['merge_votes.py']
    if old.count("runtime['promote'](current,ice | frnet,groups)") != 1:
        raise ValueError('Exp64 precedence line not found')
    modules['merge_votes.py'] = (HERE/'merge_votes_arm1.py').read_text(encoding='utf-8')
    for name, body in modules.items():
        compile(body, name, 'exec')
    if rest.count("'exp64_receipt.json'") != 1:
        raise ValueError('receipt marker')
    rest = rest.replace("'exp64_receipt.json'", "'exp84_receipt.json'")
    new = '_fresh_modules = ' + repr(modules) + '\n' + rest
    compile(new, 'exp84_cell.py', 'exec')
    before = json.dumps(nb['cells'][:-1], sort_keys=True)
    cell['source'] = new
    cell['id'] = 'exp84-frnet-exp19-tail'
    assert json.dumps(nb['cells'][:-1], sort_keys=True) == before
    meta.pop('id_no', None)
    meta.update(id='jarturo/' + SLUG, title=SLUG, code_file=SLUG + '.ipynb', is_private=True,
                enable_internet=False, enable_gpu=True, machine_shape='NvidiaTeslaT4')
    out = HERE/'kernel'
    out.mkdir(exist_ok=True)
    target = out/meta['code_file']
    target.write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    receipt = dict(parent='exp64 sealed notebook', parent_sha256=SEALED,
                   notebook_sha256=sha256(target.read_bytes()).hexdigest(), slug=meta['id'],
                   changed_modules=['merge_votes.py'], merge_votes_sha256=sha256(modules['merge_votes.py'].encode()).hexdigest())
    (HERE/'build_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=1))


if __name__ == '__main__':
    main()
