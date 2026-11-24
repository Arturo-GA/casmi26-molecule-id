import json, sys, os
nb = json.load(open(sys.argv[1], encoding='utf-8'))
out = sys.argv[2]
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    open(os.path.join(out, f'c{i:02d}_{c["cell_type"]}.txt'), 'w', encoding='utf-8').write(src)
    first = src.strip().splitlines()[0][:110] if src.strip() else ''
    print(i, c['cell_type'], len(src), first.encode('ascii', 'replace').decode())
