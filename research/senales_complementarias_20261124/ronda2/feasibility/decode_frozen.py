import ast, base64, json, sys, os, re
src = open(sys.argv[1], encoding='utf-8').read()
out = sys.argv[2]
# runner.py module text
i = src.index("MODULES['runner.py'] = ")
j = src.index('\n', i)
runner = ast.literal_eval(src[i+len("MODULES['runner.py'] = "):j])
open(os.path.join(out, 'runner.py'), 'w', encoding='utf-8').write(runner)
m = re.search(r"^FROZEN_B64\s*=\s*", src, re.M)
if m:
    j = src.index('\n', m.end())
    b = ast.literal_eval(src[m.end():j])
    raw = base64.b64decode(b)
    open(os.path.join(out, 'frozen_0465.ipynb'), 'wb').write(raw)
    nb = json.loads(raw)
    for k, c in enumerate(nb['cells']):
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        open(os.path.join(out, f'F{k:02d}_{c["cell_type"]}.txt'), 'w', encoding='utf-8').write(s)
    print('frozen cells', len(nb['cells']))
else:
    print('no FROZEN_B64 found')
