import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import ast, json
src = open(sys.argv[1], encoding='utf-8').read()
tree = ast.parse(src)
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'GP1_CFG':
        cfg = json.loads(node.value.value)
        for k, v in cfg.items():
            s = json.dumps(v)
            print(k, ':', s[:600])
