"""EXP102: apply A's own fusion on CPU to the widened-COV scores and measure, panel by panel.

Consumes the measurement kernel's ice_neg_out.json / gl_neg_out.json (per-candidate scores for the
49 blind panel molecules, produced with COV widened to the negative adducts) and asks the only
question that decides B4: on the CLEAN subset, does adding those scores win more top-1 than it
breaks, and is dMRR not negative?

Deliberate choices, stated so the numbers can be judged:
  - The fusion is the one the pipeline itself uses: within a same-formula group, z(ranker) + lam*z(ice),
    z over the non-missing with ddof=1, missing -> 0, and no reordering below min_covered=2 covered
    members. Taken from fuse.py::rerank, not reinvented.
  - Rank 1 is NOT pinned here. Pinning it would hide exactly the breakage we are trying to count.
  - Reported per panel (rypar, ciead, myco, mfsa, mycoext) as well as on the clean total, and
    bootstrapped by molecule, because a clean-total average hides which panel pays.
"""
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
LAM = 0.5
MIN_COVERED = 2
BOOT = 2000


def z(vals):
    """fuse.py::_z - z over the non-missing, ddof=1; missing / std 0 / n<2 -> 0."""
    ok = [v is not None and not (isinstance(v, float) and math.isnan(v)) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    if len(xs) < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
    sd = math.sqrt(var)
    if sd <= 0:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def load_scores(path):
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding='utf-8'))
    out = {}
    for mid, d in (raw.get('scores') or raw).items():
        if isinstance(d, dict):
            out[mid] = {k: v for k, v in d.items()
                        if v is not None and not (isinstance(v, float) and math.isnan(v))}
    return out


def rr(keys, truth):
    return 1. / (keys.index(truth) + 1) if truth in keys else 0.


def main(out_dir):
    out_dir = Path(out_dir)
    ice = load_scores(out_dir / 'ice_neg_out.json')
    gl = load_scores(out_dir / 'gl_neg_out.json')
    print(f'puntajes cargados: ice {len(ice)} moleculas, gl {len(gl)}')
    if not ice and not gl:
        print('sin puntajes: nada que medir todavia')
        return

    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}
    fz = {}
    try:
        vt = json.loads((W / 'vt_lists.json').read_text(encoding='utf-8'))
        fz = {m: (d.get('fz') or []) for m, d in vt.items()}
    except Exception as e:
        print('sin formulas por candidata, los grupos seran por formula calculada:', str(e)[:60])

    rows = []
    for m, v in lab.items():
        if m not in lists or v[1] == 'np250':
            continue
        sc = {**gl.get(m, {}), **ice.get(m, {})}
        if not sc:
            continue
        smis = lists[m][:25]
        keys = [p7.mk(s) for s in smis]
        base = list(keys)
        # group by formula: use the replay's own fz when present, else one single group
        groups = {}
        f = fz.get(m) or []
        for i, s in enumerate(smis):
            groups.setdefault(f[i] if i < len(f) else '_', []).append(i)
        rank = {i: i for i in range(len(smis))}
        for _, idx in groups.items():
            vals = [sc.get(smis[i], sc.get(keys[i])) for i in idx]
            ncov = sum(x is not None for x in vals)
            if ncov < MIN_COVERED:
                continue
            zr = z([-rank[i] for i in idx])          # the ranker's own order as its score
            zi = z(vals)
            order = sorted(range(len(idx)), key=lambda j: -(zr[j] + LAM * zi[j]))
            for pos, j in zip(idx, [idx[o] for o in order]):
                rank[pos] = rank[j]
        new = [k for _, k in sorted(zip([rank[i] for i in range(len(keys))], keys))]
        rows.append((m, v[2], rr(base, v[0]), rr(new, v[0]),
                     base[:1] == [v[0]], new[:1] == [v[0]]))

    if not rows:
        print('ninguna lista limpia recibio puntajes: nada que medir')
        return
    n = len(rows)
    b = sum(r[2] for r in rows) / n
    a = sum(r[3] for r in rows) / n
    won = sum(1 for r in rows if not r[4] and r[5])
    lost = sum(1 for r in rows if r[4] and not r[5])
    print(f'\nlimpias con puntaje: {n}')
    print(f'MRR antes {b:.5f} -> despues {a:.5f} | delta {a - b:+.5f}')
    print(f'top-1 ganados {won} | perdidos {lost}')

    per = {}
    for m, p, rb, ra, t1b, t1a in rows:
        d = per.setdefault(p, [0, 0., 0., 0, 0])
        d[0] += 1
        d[1] += rb
        d[2] += ra
        d[3] += (not t1b) and t1a
        d[4] += t1b and (not t1a)
    print('\npor panel:')
    for p, d in sorted(per.items()):
        print(f'  {p:9s} n={d[0]:3d} | MRR {d[1] / d[0]:.5f} -> {d[2] / d[0]:.5f} '
              f'({(d[2] - d[1]) / d[0]:+.5f}) | gana {d[3]} pierde {d[4]}')

    rnd = random.Random(20261212)
    deltas = []
    for _ in range(BOOT):
        s = [rows[rnd.randrange(n)] for _ in range(n)]
        deltas.append(sum(x[3] - x[2] for x in s) / n)
    deltas.sort()
    lo, hi = deltas[int(.025 * BOOT)], deltas[int(.975 * BOOT)]
    print(f'\nbootstrap por molecula ({BOOT} repeticiones): dMRR IC95 [{lo:+.5f}, {hi:+.5f}] | '
          f'P(dMRR>0) = {sum(d > 0 for d in deltas) / BOOT:.3f}')
    print(f'\ncriterio acordado: gana>pierde y dMRR no negativo -> '
          f'{"PASA" if won > lost and a - b >= 0 else "NO PASA"}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'neg_out6')
