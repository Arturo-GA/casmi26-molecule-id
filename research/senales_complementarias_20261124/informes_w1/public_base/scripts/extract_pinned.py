import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import ast, base64, os, json, hashlib
src_path, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
tree = ast.parse(open(src_path, encoding='utf-8').read())
for node in tree.body:
    if isinstance(node, ast.Assign):
        t = node.targets[0]
        if isinstance(t, ast.Subscript) and isinstance(node.value, ast.Constant):
            name = t.slice.value if isinstance(t.slice, ast.Constant) else None
            if name:
                p = os.path.join(outdir, 'mod_' + name)
                open(p, 'w', encoding='utf-8').write(node.value.value)
                print('module', name, len(node.value.value))
        elif isinstance(t, ast.Name) and t.id == 'FROZEN_B64':
            data = base64.b64decode(node.value.value)
            print('frozen sha', hashlib.sha256(data).hexdigest(), len(data))
            open(os.path.join(outdir, 'frozen_0465.ipynb'), 'wb').write(data)
