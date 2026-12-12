"""EXP102 V-3: tell REWRITING apart from SUBSTITUTION in the string churn between stages.

v2.py showed 3262 strings arriving and 3255 leaving between submission_pre_e180x.csv and the final lists.
That alone does not say whether a layer rewrote a molecule's SMILES or simply swapped one candidate for a
different structure - and the difference matters: a rewrite can silently change stereochemistry or the
tautomer written out, while a swap is the layer doing its job.

The test: for every row, pair the strings that left with the strings that arrived and compare their
scorer keys. A leaving string and an arriving string that share a metric key are the SAME molecule
written two ways - that is a rewrite. Different keys mean different structures - a substitution.
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
STAGES = ['submission_pre_e180x.csv', 'submission_arm1.csv', 'submission_pre_overlay.csv']


def lists_of(p):
    t = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [x for x in s.split(';') if x] for m, s in t.iloc[:, :2].values}


def main():
    fin = lists_of(W / 'submission.csv')
    for st in STAGES:
        old = lists_of(W / st)
        rewrites, subs, rows_rw = 0, 0, 0
        examples = []
        for m in old:
            if m not in fin:
                continue
            a, b = set(old[m]), set(fin[m])
            gone, new = a - b, b - a
            if not (gone and new):
                continue
            kg = {s: p7.mk(s) for s in gone}
            kn = {s: p7.mk(s) for s in new}
            shared = set(kg.values()) & set(kn.values())
            if shared:
                rows_rw += 1
                for s, k in kg.items():
                    if k in shared:
                        t = next(x for x, kk in kn.items() if kk == k)
                        rewrites += 1
                        if len(examples) < 3:
                            examples.append((m, s, t))
            subs += len(new) - len(shared)
        print(f'{st:30s} | rows with churn and a shared key (REWRITES) {rows_rw:3d} | '
              f'rewritten strings {rewrites:4d} | genuine substitutions {subs:4d}')
        for m, s, t in examples:
            print(f'    {m}: {s[:60]}  ->  {t[:60]}')
    print('\nA rewrite count of 0 means our layers only reorder and substitute candidates;')
    print('they never re-render a molecule\'s SMILES, so no structure can change silently.')


if __name__ == '__main__':
    main()
