"""B0, pod side: two data checks that write JSON files (no identities involved).

  python checks.py msg     --panel-fp in/panel_fp_check.npy --formulas in/panel_formulas.parquet --msg MSGDIR --out io/check_msg.json
      Panel molecules whose Morgan-4096 bits are identical to a MassSpecGym row (train/val/test of msg_compact).
  python checks.py parity  --a feat_par_full --b feat_par_top --out io/check_parity.json
      Same simulated spectra featurised with all their peaks and with the 64 most intense: share of identical tokens.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def msg(a):
    pan = np.load(a.panel_fp)
    ids = pd.read_parquet(a.formulas).molecule_id.to_numpy()
    assert len(ids) == len(pan)
    res = {}
    for split in ('train', 'val', 'test'):
        fps = np.load(Path(a.msg) / split / 'part_00000' / 'fingerprints.npy')
        seen = {r.tobytes() for r in fps}
        hit = [str(i) for i, r in zip(ids, pan) if r.tobytes() in seen]
        res[split] = dict(rows=int(len(fps)), panel_hits=len(hit), by_panel=pd.Series([h.rsplit('_', 1)[0] for h in hit]).value_counts().to_dict(), ids=hit)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print({k: (v['panel_hits'], v['by_panel']) for k, v in res.items()})


def parity(a):
    def load(d):
        d = Path(d)
        row = np.load(d / 'row.npy')
        o = np.argsort(row)
        return row[o], np.load(d / 'form_vec.npy')[o], np.load(d / 'intens.npy')[o], np.load(d / 'length.npy')[o]
    ra, fa, ia, la = load(a.a)
    rb, fb, ib, lb = load(a.b)
    assert np.array_equal(ra, rb)
    same_len = la == lb
    same_form = (fa == fb).all((1, 2))
    same_int = np.isclose(ia.astype(np.float32), ib.astype(np.float32), atol=1e-3).all(1)
    ident = same_len & same_form & same_int
    res = dict(rows=int(len(ra)), identical_tokens=float(ident.mean()), same_length=float(same_len.mean()), same_formulas=float((same_len & same_form).mean()),
               fragments_full_mean=float((la.astype(int) - 1).mean()), fragments_top_mean=float((lb.astype(int) - 1).mean()))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['msg', 'parity'])
    ap.add_argument('--panel-fp')
    ap.add_argument('--formulas')
    ap.add_argument('--msg')
    ap.add_argument('--a')
    ap.add_argument('--b')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    (msg if a.what == 'msg' else parity)(a)


if __name__ == '__main__':
    main()
