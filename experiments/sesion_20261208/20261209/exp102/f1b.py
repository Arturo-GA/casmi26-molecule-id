"""EXP102 F-1b: head divergence on the VISIBLE TEST, from the CSVs the kernels themselves wrote.

This is the column segundo_final.md was missing: not panel molecules, but real test queries. The files are
each kernel's own output, so the comparison is between the exact lists that were submitted - no
reconstruction. They cover the commit run's subset of the test, which is stated with the count rather
than passed off as the whole test.
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
F = HERE / 'finals'
BASE = 'casmi26-0532-iter17-frnet-exp19tail'
NAMES = {BASE: '59637501 base 0.532', 'casmi26-0532-vt-all': '59724575 VT todas 0.531',
         'casmi26-0532-vt-c05-all': '59724571 VT c05 todas 0.529',
         'casmi26-0532-vt-all-tf': '(vt-all-tf, no enviado)'}


def lists_of(d):
    p = F / d / 'submission.csv'
    if not p.is_file():
        return None
    t = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [x for x in s.split(';') if x][:25] for m, s in t.iloc[:, :2].values}


def main():
    base = lists_of(BASE)
    print(f'visible-test molecules in the base kernel output: {len(base)}')
    for d, label in NAMES.items():
        if d == BASE:
            continue
        L = lists_of(d)
        if L is None:
            print(f'{label}: no CSV downloaded')
            continue
        common = [m for m in L if m in base]
        h = sum(1 for m in common if L[m][:1] != base[m][:1])
        any_ = sum(1 for m in common if L[m] != base[m])
        memb = sum(len(set(L[m]) ^ set(base[m])) for m in common)
        print(f'{label:32s} | common {len(common):4d} | rank-1 differs {h:4d} '
              f'({h/len(common):.1%}) | any difference {any_:4d} | '
              f'top-25 membership changes {memb}')


if __name__ == '__main__':
    main()
