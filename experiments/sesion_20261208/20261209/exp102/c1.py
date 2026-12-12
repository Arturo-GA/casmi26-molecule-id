"""EXP102 C-1/C-4/C-9: free slots, dead slots and salts in a submission CSV.

Counts, per list: length, empty entries, candidates RDKit cannot read, metric_key == None,
duplicates under the official scorer key (stereo removed -> canonical tautomer -> InChIKey[:14]),
the 'CCO' fallback, and multi-component candidates (salts with a counter-ion). Everything it
reports is a wasted rank slot, so removing it can only raise MRR.

Usage: python c1.py <submission.csv> [more.csv ...]
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\tools')
import metric_key as MK  # noqa: E402


def keys_chunk(smis):
    return [MK.metric_key(s) for s in smis]


def report(path):
    import pandas as pd
    d = pd.read_csv(path)
    lists = [[c for c in str(s).split(';')] for s in d.smiles]
    uniq = sorted({c for L in lists for c in L})
    with ProcessPoolExecutor() as ex:
        ch = [uniq[i:i + 400] for i in range(0, len(uniq), 400)]
        km = dict(zip(uniq, [k for part in ex.map(keys_chunk, ch) for k in part]))
    n = len(d)
    stat = Counter()
    free = dups = 0
    lens = Counter()
    for L in lists:
        ne = [c for c in L if c.strip()]
        lens[len(ne)] += 1
        stat['empty'] += len(L) - len(ne)
        if len(ne) < 25:
            free += 25 - len(ne)
        if len(ne) <= 1:
            stat['single_or_empty_list'] += 1
        if any(c.strip() == 'CCO' for c in L):
            stat['has_CCO'] += 1
        seen = set()
        for c in ne:
            k = km.get(c)
            if k is None:
                stat['unparseable'] += 1
            elif k in seen:
                dups += 1
            else:
                seen.add(k)
            if '.' in c:
                stat['multicomponent'] += 1
    print(f'== {path}')
    print(f'   rows {n}   free slots (lists under 25) {free}   duplicate slots under scorer key {dups}')
    print(f'   lists under 25: {sum(v for k, v in lens.items() if k < 25)}   '
          f'length histogram (shortest 6) {sorted(lens.items())[:6]}')
    for k, v in sorted(stat.items()):
        print(f'   {k}: {v}')
    print(f'   recoverable slots total: {free + dups + stat["unparseable"]}', flush=True)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        report(p)
