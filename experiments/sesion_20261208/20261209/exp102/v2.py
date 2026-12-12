"""EXP102 V-2: do our own layers rewrite the SMILES strings, or only reorder them?

It matters because the scorer canonicalises anyway, but a layer that REGENERATES a SMILES could silently
change a structure (lost stereo, a different tautomer written out) while looking like a reorder. So this
compares, row by row and byte for byte, the multiset of SMILES strings in each stage's snapshot against
the final list: only reordering is acceptable, plus genuine insertions from the tail layer.

Also times the submission validator, to know whether a quiet watcher is working or stuck.
"""
import sys
import time
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
W = HERE.parent / 'exp100/out/w_base'
FINAL = 'submission.csv'
STAGES = ['submission_pre_e180x.csv', 'submission_before_vt.csv', 'submission_pre_overlay.csv',
          'submission_arm1.csv', 'submission_base0531.csv']


def lists_of(p):
    t = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [x for x in s.split(';') if x] for m, s in t.iloc[:, :2].values}


def main():
    fin = lists_of(W / FINAL)
    print(f'final lists: {len(fin)} rows\n')
    for st in STAGES:
        p = W / st
        if not p.is_file():
            print(f'{st:34s} | not present')
            continue
        old = lists_of(p)
        common = [m for m in old if m in fin]
        reorder = added = removed = rewritten = 0
        for m in common:
            a, b = set(old[m]), set(fin[m])
            if a == b:
                if old[m] != fin[m]:
                    reorder += 1
                continue
            # strings that left and strings that arrived
            gone, new = a - b, b - a
            added += len(new)
            removed += len(gone)
            if gone and new:
                rewritten += 1
        print(f'{st:34s} | rows {len(common):3d} | pure reorder {reorder:3d} | '
              f'strings added {added:4d} | strings removed {removed:4d} | '
              f'rows with both (possible rewrite) {rewritten:3d}')

    print('\ntiming the submission validator on a real 400-row kernel output')
    csv = HERE / 'finals/casmi26-0532-iter17-frnet-exp19tail/submission.csv'
    if csv.is_file():
        t0 = time.time()
        import subprocess
        r = subprocess.run([sys.executable, '-B', '-W', 'ignore', str(HERE / 'validar_envio.py'), str(csv)],
                           capture_output=True, text=True)
        print(f'  took {time.time() - t0:.1f} s | exit {r.returncode} | {r.stdout.strip().splitlines()[-1]}')


if __name__ == '__main__':
    main()
