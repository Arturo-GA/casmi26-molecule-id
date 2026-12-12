"""EXP102: does the replay's own layer log say what submission_arm1.csv is?"""
import json
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
P = r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp100\out\w_base\layers_log.json'
d = json.load(open(P, encoding='utf-8'))
s = json.dumps(d, ensure_ascii=False)
print(f'tipo {type(d).__name__} | {len(s)} caracteres')
for m in re.finditer(r'.{0,80}arm1.{0,80}', s):
    print('  arm1 ->', m.group(0))
if isinstance(d, list):
    print('\nprimeras entradas:')
    for e in d[:8]:
        print('  ', str(e)[:170])
elif isinstance(d, dict):
    print('\nclaves:', list(d)[:20])
    for k in list(d)[:8]:
        print(f'  {k}: {str(d[k])[:150]}')
