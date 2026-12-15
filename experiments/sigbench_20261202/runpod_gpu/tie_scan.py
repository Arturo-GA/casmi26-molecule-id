"""How many test molecules have an adduct tie in a merged spectrum? (sigbench_20261202, Enmienda 21)

casmi/engine.py labels each per-mode merged spectrum with max(set(adducts), key=adducts.count); with a tie, the label
depends on the process's string hash seed, so the merged FPNet input (adduct embedding) can change from one process to
the next. This scan replays the spectrum selection of engine_features.query_spectra (test adducts only, first
MAX_Q = 16 rows per molecule in file order) and counts the molecules whose positive or negative group has two or more
adducts sharing the top count. Optional MIDS files restrict the count to a run's molecules.
Run: .venv\\Scripts\\python.exe -B experiments\\sigbench_20261202\\runpod_gpu\\tie_scan.py [MIDS_FILE ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments' / 'sigbench_20261202' / 'data' / 'code'))
from casmi import chem  # noqa: E402

MAX_Q = 16


def ties(test: pd.DataFrame):
    out = {}
    ok = set(chem.TEST_ADDUCTS)
    for mid, g in test.groupby(test.molecule_id.astype(str), sort=False):
        rows = [(str(a), 1 if str(m) == 'positive' else -1) for a, m in zip(g.adduct, g.ionization_mode) if str(a) in ok]
        rows = rows[:MAX_Q]
        tie = {}
        for md in (1, -1):
            c = Counter(a for a, m in rows if m == md)
            if len(c) > 1:
                top = max(c.values())
                tied = sorted(a for a, n in c.items() if n == top)
                if len(tied) > 1:
                    tie[md] = dict(tied=tied, count=top, n_spectra=sum(c.values()))
        out[mid] = tie
    return out


def main():
    te = pd.read_parquet(ROOT / 'data' / 'test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode'])
    t = ties(te)
    rep = dict(test_molecules=len(t), with_tie=sum(bool(v) for v in t.values()),
               tie_positive=sum(1 in v for v in t.values()), tie_negative=sum(-1 in v for v in t.values()),
               tied_adduct_sets=Counter(' | '.join(x['tied']) for v in t.values() for x in v.values()).most_common(12))
    for f in sys.argv[1:]:
        mids = [m.strip() for m in Path(f).read_text().split() if m.strip()]
        hit = [m for m in mids if t.get(m)]
        rep[f'mids:{Path(f).parent.name}'] = dict(molecules=len(mids), with_tie=len(hit), examples=hit[:10])
    print(json.dumps(rep, indent=1))
    out = ROOT / 'experiments' / 'sigbench_20261202' / 'results' / 'runpod_gpu' / 'tie_scan.json'
    out.write_text(json.dumps(dict(rep, ties={k: v for k, v in t.items() if v}), indent=1, default=str), encoding='utf-8')
    print('->', out)


if __name__ == '__main__':
    main()
