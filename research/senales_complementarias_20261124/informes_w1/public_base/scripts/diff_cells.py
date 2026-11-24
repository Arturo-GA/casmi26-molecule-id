import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json, difflib
def cells(p):
    nb = json.load(open(p, encoding='utf-8'))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells']]
a = cells(sys.argv[1]); b = cells(sys.argv[2])
for pair in sys.argv[3:]:
    i, j = map(int, pair.split(':'))
    print(f'##### A[{i}] vs B[{j}]')
    for l in difflib.unified_diff(a[i].splitlines(), b[j].splitlines(), lineterm='', n=0):
        print(l[:300])
