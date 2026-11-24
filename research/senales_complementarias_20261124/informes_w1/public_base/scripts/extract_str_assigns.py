import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import ast, os
src_path, outdir = sys.argv[1], sys.argv[2]
minlen = int(sys.argv[3]) if len(sys.argv) > 3 else 500
os.makedirs(outdir, exist_ok=True)
tree = ast.parse(open(src_path, encoding='utf-8').read())
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and len(node.value.value) >= minlen:
        name = node.targets[0].id
        open(os.path.join(outdir, name + '.py'), 'w', encoding='utf-8').write(node.value.value)
        print(name, len(node.value.value), node.value.value.count('\n'))
