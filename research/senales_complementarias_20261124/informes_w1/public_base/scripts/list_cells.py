import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json, sys, os
path = sys.argv[1]
outdir = sys.argv[2] if len(sys.argv) > 2 else None
nb = json.load(open(path, encoding='utf-8'))
cells = nb['cells']
print("n_cells", len(cells))
for i, c in enumerate(cells):
    src = c.get('source', '')
    if isinstance(src, list):
        src = ''.join(src)
    lines = src.splitlines()
    first = [l for l in lines if l.strip()][:2]
    outs = c.get('outputs', [])
    osz = 0
    for o in outs:
        if 'text' in o:
            t = o['text']; t = ''.join(t) if isinstance(t, list) else t; osz += len(t)
        elif 'data' in o:
            for k, v in o['data'].items():
                v = ''.join(v) if isinstance(v, list) else v
                osz += len(v)
    print(f"[{i}] {c['cell_type']} src={len(src)} lines={len(lines)} out={osz} | " + " || ".join(x[:110] for x in first))
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        ext = 'py' if c['cell_type'] == 'code' else 'md'
        with open(os.path.join(outdir, f"cell_{i:02d}.{ext}"), 'w', encoding='utf-8') as f:
            f.write(src)
        if outs:
            with open(os.path.join(outdir, f"cell_{i:02d}.out.txt"), 'w', encoding='utf-8') as f:
                for o in outs:
                    if 'text' in o:
                        t = o['text']; t = ''.join(t) if isinstance(t, list) else t; f.write(t)
                    elif 'data' in o:
                        for k, v in o['data'].items():
                            if k.startswith('text/plain') or k.startswith('text/html'):
                                v = ''.join(v) if isinstance(v, list) else v
                                f.write(f"--- {k}\n{v[:20000]}\n")
                    elif o.get('output_type') == 'error':
                        f.write("ERROR: " + o.get('ename','') + ' ' + o.get('evalue','') + "\n")
