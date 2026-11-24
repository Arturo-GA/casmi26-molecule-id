import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import ast, os, base64
src_path, outdir, varname = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
tree = ast.parse(open(src_path, encoding='utf-8').read())
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == varname and isinstance(node.value, ast.Dict):
        for k, v in zip(node.value.keys, node.value.values):
            data = base64.b64decode(v.value)
            open(os.path.join(outdir, k.value), 'wb').write(data)
            print(k.value, len(data), data.count(b'\n'))
