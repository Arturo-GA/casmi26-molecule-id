"""C0 pod: choice of C between A and AC on the 500 validation molecules (PROTOCOL 5), before A or AC scores any panel.

    choose_c.py --truth in/val_truth.json --io io --out io/choice.json

Rank of the true structure among its candidates by the runner score gl_ex_mean (ties: mean rank; a null score ranks
below every scored candidate), reciprocal rank per item; MRR per adduct ([M+H]+ items from the positive runner,
[M-H]- items from the negative copy); the arm's value = mean of the two MRRs. C = AC if value(AC) - value(A) >= 0.01,
else A (also when AC failed or is missing). C2 = AC2 if C = AC, else A2. Z and A2 are reported when present, never
used. Writes io/choice.json and prints C.
"""
import argparse
import json
from pathlib import Path

MARGIN = 0.01


def ranks(scores, truth):
    out = {}
    for mid, d in scores.items():
        t = truth[mid]
        v = {s: (float('-inf') if x is None else float(x)) for s, x in d.items()}
        tv = v[t]
        better = sum(1 for x in v.values() if x > tv)
        ties = sum(1 for x in v.values() if x == tv)          # the truth itself included
        out[mid] = better + (ties + 1) / 2.0
    return out


def arm_value(io, arm, truth):
    res = {}
    for mode, tag in (('pos', '[M+H]+'), ('neg', '[M-H]-')):
        f = io / f'score_{arm}_val_{mode}.json'
        if not f.exists():
            return None
        r = ranks(json.loads(f.read_text()), truth)
        n = len(r)
        res[tag] = dict(items=n, mrr=sum(1 / x for x in r.values()) / max(1, n),
                        top1=sum(1 for x in r.values() if x == 1.0) / max(1, n),
                        top3=sum(1 for x in r.values() if x <= 3.0) / max(1, n))
    res['value'] = (res['[M+H]+']['mrr'] + res['[M-H]-']['mrr']) / 2
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--truth', required=True)
    ap.add_argument('--io', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    truth = json.loads(Path(a.truth).read_text())
    io = Path(a.io)
    arms = {k: arm_value(io, k, truth) for k in ('Z', 'A', 'A2', 'AC')}
    if arms['A'] is None:
        raise SystemExit('A has no validation scores: no choice possible')
    if arms['AC'] is None:
        c, why = 'A', 'AC missing'
        diff = None
    else:
        diff = arms['AC']['value'] - arms['A']['value']
        c = 'AC' if diff >= MARGIN else 'A'
        why = f'AC - A = {diff:+.4f} ({">=" if diff >= MARGIN else "<"} {MARGIN})'
    rep = dict(C=c, C2='AC2' if c == 'AC' else 'A2', rule=f'C = AC if mean MRR([M+H]+, [M-H]-) of AC - A >= {MARGIN}',
               reason=why, diff_ac_minus_a=diff, arms=arms)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(dict(C=c, reason=why, values={k: (v['value'] if v else None) for k, v in arms.items()})))


if __name__ == '__main__':
    main()
