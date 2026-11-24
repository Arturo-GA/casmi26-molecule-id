import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json, hashlib, difflib
def cells(p):
    nb = json.load(open(p, encoding='utf-8'))
    out = []
    for c in nb['cells']:
        s = c.get('source', ''); s = ''.join(s) if isinstance(s, list) else s
        out.append((c['cell_type'], s))
    return out
a = cells(sys.argv[1]); b = cells(sys.argv[2])
ha = [hashlib.md5(s.encode()).hexdigest()[:8] for _, s in a]
hb = [hashlib.md5(s.encode()).hexdigest()[:8] for _, s in b]
print('A cells', len(a), 'B cells', len(b))
sm = difflib.SequenceMatcher(a=ha, b=hb, autojunk=False)
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == 'equal':
        print(f'equal A[{i1}:{i2}] = B[{j1}:{j2}]')
    else:
        print(f'{tag} A[{i1}:{i2}] -> B[{j1}:{j2}]')
        for i in range(i1, i2):
            first = [l for l in a[i][1].splitlines() if l.strip()][:1]
            print(f'   A[{i}] {a[i][0]} len={len(a[i][1])} | {first[0][:120] if first else ""}')
        for j in range(j1, j2):
            first = [l for l in b[j][1].splitlines() if l.strip()][:1]
            print(f'   B[{j}] {b[j][0]} len={len(b[j][1])} | {first[0][:120] if first else ""}')
