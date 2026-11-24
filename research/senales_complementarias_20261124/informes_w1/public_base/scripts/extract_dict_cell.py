import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import ast, os
src_path, outdir, varname = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
tree = ast.parse(open(src_path, encoding='utf-8').read())
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == varname and isinstance(node.value, ast.Dict):
        for k, v in zip(node.value.keys, node.value.values):
            if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                p = os.path.join(outdir, k.value.replace('/', '__'))
                open(p, 'w', encoding='utf-8').write(v.value)
                print(k.value, len(v.value), v.value.count('\n'))
# also write other string constants written via open(...).write('...')
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'write' and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and len(node.args[0].value) > 200:
        # find filename from the open() call
        try:
            fn = node.func.value.args[0]
            name = ast.unparse(fn)
        except Exception:
            name = 'unknown'
        safe = ''.join(c if c.isalnum() or c in '._' else '_' for c in name)[-60:]
        p = os.path.join(outdir, 'written_' + safe + '.py')
        open(p, 'w', encoding='utf-8').write(node.args[0].value)
        print('written', name, len(node.args[0].value))
