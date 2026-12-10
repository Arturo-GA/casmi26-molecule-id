"""EXP92: layers vs .531 on the 250 Enveda NP examples (train without them; models may have seen them).
Read as a class-1-like loss check: correct first places of .531 that each layer loses."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

LAB = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((HERE / 'labels.json').read_bytes())}
LAYERS = ['base0531', 'frnet', 'exp64', 'arm1', 'tail_only']
_cache = {}


def mk(s):
    if s not in _cache:
        _cache[s] = metric_key(s)
    return _cache[s]


def ranks(f):
    d = pd.read_csv(f, keep_default_na=False)
    out = {}
    for m, x in zip(d.molecule_id, d.smiles):
        r, seen = 0, []
        for s in [s for s in str(x).split(';') if s][:25]:
            k = mk(s)
            if k in seen:
                continue
            seen.append(k)
            if k == LAB[m]:
                r = len(seen); break
        out[m] = r
    return pd.Series(out)


def main():
    R = pd.DataFrame({l: ranks(HERE / 'np_out' / f'submission_{l}.csv') for l in LAYERS})
    rr = R.map(lambda r: 1 / r if 0 < r <= 25 else 0.0)
    res = {}
    for l in LAYERS:
        res[l] = dict(mrr=round(float(rr[l].mean()), 4), top1=int((R[l] == 1).sum()),
                      delta=round(float((rr[l] - rr.base0531).mean()), 4),
                      first_lost=int(((R.base0531 == 1) & (R[l] != 1)).sum()),
                      first_gained=int(((R.base0531 != 1) & (R[l] == 1)).sum()),
                      lost_ids=sorted(R.index[(R.base0531 == 1) & (R[l] != 1)]))
    res['exp64_lost_arm1_kept'] = sorted(R.index[(R.base0531 == 1) & (R.exp64 != 1) & (R.arm1 == 1)])
    R.to_csv(HERE / 'np_ranks.csv')
    (HERE / 'eval_np.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'lost_ids'} if isinstance(v, dict) else v for k, v in res.items()}, indent=1))


if __name__ == '__main__':
    main()
