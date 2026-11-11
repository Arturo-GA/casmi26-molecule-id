"""Decode public notebook text for static review. Never execute notebook code."""
from __future__ import annotations
import ast
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'research/review_20261103/alexchilton_0480/casmi26-lb-0-480-neural-ensemble.ipynb'
DEST = Path(__file__).resolve().parent / 'source0480'

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def main():
    raw = SOURCE.read_bytes()
    nb = json.loads(raw)
    constants, modules = {}, {}
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if 'FROZEN_B64 =' not in src:
            continue
        for node in ast.parse(src).body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            try:
                val = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(target, ast.Name):
                constants[target.id] = val
            elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'MODULES':
                modules[ast.literal_eval(target.slice)] = val
    frozen = base64.b64decode(constants['FROZEN_B64'], validate=True)
    assert sha(frozen) == constants['FROZEN_SHA256']
    for name, src in modules.items():
        assert Path(name).name == name
        assert sha(src.encode()) == constants['MODULE_SHA256'][name], name
    files = {}
    def save(rel, content):
        p = DEST / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode('utf-8') if isinstance(content, str) else content
        p.write_bytes(data)
        files[rel] = {'sha256': sha(data), 'bytes': len(data)}
    save('frozen.ipynb', frozen)
    for name, src in modules.items():
        save('modules/' + name, src)
    for group, obj in [('outer', nb), ('frozen', json.loads(frozen))]:
        for idx, cell in enumerate(obj['cells']):
            if cell['cell_type'] == 'code':
                save(f'{group}/cell_{idx:02d}.py', ''.join(cell['source']))
    manifest = dict(source=str(SOURCE.relative_to(ROOT)), source_sha256=sha(raw),
                    source_url='https://www.kaggle.com/code/alexchilton/casmi26-lb-0-480-neural-ensemble',
                    frozen_sha256=sha(frozen), module_hashes_verified=True,
                    notebook_code_executed=False, files=files)
    (DEST / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k != 'files'}, indent=2))

if __name__ == '__main__':
    main()
