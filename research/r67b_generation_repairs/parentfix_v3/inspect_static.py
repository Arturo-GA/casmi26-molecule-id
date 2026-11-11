"""Extract AST literal source only; never execute downloaded notebook code."""
import ast
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT.parents[1] / 'r67_class3_generation_audit' / 'source0480'
source = ROOT / 'casmi26-n480-control-parentfix-v3.ipynb'
notebook = json.loads(source.read_text(encoding='utf-8'))
out = ROOT / 'decoded'
out.mkdir(exist_ok=True)
sha = lambda value: hashlib.sha256(value).hexdigest()
reference = {sha(path.read_bytes()):str(path.relative_to(REF))
             for path in (REF/'outer').glob('*.py')}
report = {'notebook_sha256': sha(source.read_bytes()),
          'source_executed': False, 'parent_sources': [], 'helper_sources': []}
for idx, cell in enumerate(notebook['cells']):
    if cell['cell_type'] != 'code':
        continue
    text = ''.join(cell.get('source', []))
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                t.id == '_n480_parent_source' for t in node.targets):
            literal = ast.literal_eval(node.value)
            data = literal.encode('utf-8')
            path = out/f'parent_cell_{idx:02d}.py'
            path.write_bytes(data)
            report['parent_sources'].append({'notebook_cell': idx,
                'sha256': sha(data), 'exact_0480_match': reference.get(sha(data))})
            for assignment in ast.walk(ast.parse(literal)):
                if not isinstance(assignment, ast.Assign):
                    continue
                names = [t.id for t in assignment.targets if isinstance(t, ast.Name)]
                if 'FROZEN_B64' in names:
                    blob = base64.b64decode(ast.literal_eval(assignment.value))
                    (out/'frozen.ipynb').write_bytes(blob)
                    report['frozen_sha256'] = sha(blob)
                    report['frozen_exact_0480_match'] = blob == (REF/'frozen.ipynb').read_bytes()
        if idx == 15 and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                node.func.attr == 'write_text' and isinstance(node.func.value, ast.Name) and \
                node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value,str):
            name=node.func.value.id
            if name not in ('_helper','_midx','_compact_program'):
                continue
            data=node.args[0].value.encode('utf-8')
            path=out/f'{name.strip("_")}.py'
            path.write_bytes(data)
            report['helper_sources'].append({'name':path.name,'sha256':sha(data)})
report['all_parent_sources_match_0480']=all(row['exact_0480_match'] for row in report['parent_sources'])
(ROOT/'STATIC_CHECKS.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
