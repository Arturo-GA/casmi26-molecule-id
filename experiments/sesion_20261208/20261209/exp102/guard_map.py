"""Guard: is the shipped adduct map the 2.1 one, and does every negative adduct map to a negative ion?

Parsed as text, so nothing from the downloaded package is imported or executed on this machine.
"""
import re
from pathlib import Path

SRC = (Path(__file__).resolve().parent /
       'proc_iceberg/ice/src/ms_pred/common/chem_utils.py')

lines = SRC.read_text(encoding='utf-8').splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith('ion2onehot_pos'))
end = next(i for i in range(start, len(lines)) if lines[i].strip() == '}')
d = {}
for l in lines[start + 1:end]:
    if l.lstrip().startswith('#'):        # the 2.0 indices are commented out - they must NOT count
        continue
    # the key ends with the charge, not with ']' - e.g. "[M+H]+", so do not anchor on a closing bracket
    m = re.search(r'"(\[[^"]+)"\s*:\s*(\d+)', l)
    if m:
        d[m.group(1)] = int(m.group(2))
print(f'parsed lines {start + 1}..{end} of {SRC.name}, comments skipped')
back = {}
for k, v in d.items():          # first spelling wins, as onehot_pos2ion would build it
    back.setdefault(v, k)
mx = max(d.values())
print(f'keys {len(d)} | max index {mx} -> {"2.1 map" if mx == 13 else "NOT the 2.1 map"}')
bad = []
for a in ('[M+H]+', '[M+Na]+', '[M-H]-', '[M+Cl]-', '[M+CHO2]-', '[M+NH4]+', '[M+H-CH2O2]+'):
    i = d.get(a)
    b = back.get(i)
    ok = (b or '?').endswith('-') == a.endswith('-')
    bad += [] if ok else [a]
    print(f'  {a:16s} -> index {i} -> {b:16s} sign {"ok" if ok else "MISMATCH"}')
print('\nverdict:', 'PASS' if mx == 13 and not bad else f'FAIL {bad}')
