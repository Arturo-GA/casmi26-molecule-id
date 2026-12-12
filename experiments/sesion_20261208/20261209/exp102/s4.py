"""EXP102 S-4: SpecBridge as an independent judge of the final rank-1 / rank-2 pair.

Why SpecBridge is admissible as NEW evidence: it is not in the public stack, and nothing in it saw NIST.
Its adapter was trained on MassSpecGym's train fold; its encoders are DreaMS (public GNPS-style spectra)
and ChemBERTa (13M PubChem SMILES). Exp50 also verified, by crossing the official identities and the
published MGF's SMILES connectivity, that no panel identity is in the adapter's training fold.

Why this is nearly free: exp50 already scored the panel and froze the per-candidate scores in
blind_scores.json, so this measures a gate over scores that already exist - no inference, no GPU.

What exp50 already closed, so this does not repeat it: promoting SpecBridge's leader (-0.12 to -0.17),
adding it as a fixed-weight voter (-0.0025), replacing DreaMS with it, and gating on ISDB agreement
(0 rescues, 0 losses). The narrower question left open is the one measured here: on OUR current final
lists, does a SpecBridge margin on the rank-1/rank-2 pair alone identify the 2 of 69 we would need?

Protocol as required: the panel halves are stratified by group, the rule is chosen on half A and measured
on half B, with a paired bootstrap on the held-out half. Bar: precision >= 65% and net >= +3 on B.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
SB = ROOT / 'exp50/specbridge/blind_scores.json'
B = 2000


def main():
    raw = json.loads(SB.read_text(encoding='utf-8'))
    sc = {}
    for panel, arms in raw.items():
        for mid, lst in (arms.get('actual') or {}).items():
            sc[str(mid)] = {k: float(v) for k, v in lst}
    print(f'SpecBridge scores available for {len(sc)} molecules '
          f'(panels: {", ".join(raw)})')

    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    rows = []
    for m, s in sub.iloc[:, :2].values:
        if m not in p7.LAB or m not in sc:
            continue
        if p7.LAB[m][1] == 'np250':      # 248 of its 250 truths are in the official train
            continue
        L = [t for t in s.split(';') if t][:25]
        if len(L) < 2:
            continue
        k1, k2 = p7.mk(L[0]), p7.mk(L[1])
        d = sc[m]
        if k1 not in d or k2 not in d:
            continue
        tr = p7.LAB[m][0]
        rows.append({'molecule_id': m, 'grupo': p7.LAB[m][1], 's1': d[k1], 's2': d[k2],
                     'margin': d[k2] - d[k1],
                     'label': 1 if tr == k2 else (0 if tr == k1 else -1)})
    d = pd.DataFrame(rows)
    print(f'pairs where SpecBridge scores BOTH candidates: {len(d)}')
    if len(d) < 30:
        print('too few pairs to measure anything; stopping'); return
    print(f'  truth at rank 2: {int((d.label==1).sum())} | at rank 1: {int((d.label==0).sum())} | '
          f'neither: {int((d.label==-1).sum())}')
    print(f'  by group: {d.grupo.value_counts().to_dict()}')

    print('\ndoes the margin separate the two cases at all?')
    for lab, name in ((1, 'truth at rank 2'), (0, 'truth at rank 1'), (-1, 'neither')):
        s = d[d.label == lab].margin
        if len(s):
            print(f'  {name:16}: n {len(s):3d} | margin mean {s.mean():+.4f} | median {s.median():+.4f} | '
                  f'share > 0 {(s > 0).mean():.0%}')
    w = d[d.label >= 0]
    if len(w) > 5:
        from scipy.stats import mannwhitneyu
        u = mannwhitneyu(d[d.label == 1].margin, d[d.label == 0].margin, alternative='greater')
        print(f'  Mann-Whitney (rank-2 truths have a larger margin): p = {u.pvalue:.3f}')

    rng = np.random.default_rng(13)
    half = np.zeros(len(d), bool)
    for _, ix in d.groupby('grupo').groups.items():
        pos = np.array([d.index.get_loc(i) for i in ix])
        half[rng.permutation(pos)[:len(pos) // 2]] = True
    A, B_ = d[half], d[~half]
    print(f'\nhalf A {len(A)} (truth at 2: {int((A.label==1).sum())}) | '
          f'half B {len(B_)} (truth at 2: {int((B_.label==1).sum())})')

    def sc_rule(x, th):
        s = x[x.margin > th]
        win = int((s.label == 1).sum()); lose = int((s.label == 0).sum())
        neu = int((s.label == -1).sum()); dec = win + lose
        return win, lose, neu, (win / dec if dec else np.nan), win - lose

    ths = np.round(np.arange(0.0, 0.26, 0.01), 2)
    best = None
    print('\nmargin threshold on half A (threshold, fired, win, lose, precision, net)')
    for th in ths:
        win, lose, neu, prec, net = sc_rule(A, th)
        if win + lose + neu:
            print(f'  >{th:.2f}: fired {win+lose+neu:3d}  win {win:2d}  lose {lose:2d}  '
                  f'prec {prec if prec == prec else float("nan"):.2f}  net {net:+d}')
        if best is None or (net, prec if prec == prec else 0) > (best[0], best[1]):
            best = (net, prec if prec == prec else 0, th)
    th = best[2]
    win, lose, neu, prec, net = sc_rule(B_, th)
    print(f'\nthe threshold chosen on A (margin > {th:.2f}) measured on half B:')
    print(f'  fired {win+lose+neu} | win {win} | lose {lose} | neutral {neu} | '
          f'precision {prec if prec == prec else float("nan"):.2f} | net {net:+d}')
    print(f'  MRR effect on half B: {0.5 * net / len(B_):+.5f} over its {len(B_)} molecules')

    sel = (B_.margin > th).to_numpy()
    lab = B_.label.to_numpy()
    gain = np.where(sel & (lab == 1), 0.5, np.where(sel & (lab == 0), -0.5, 0.0))
    reps = np.array([gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(B)])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    print(f'  bootstrap of that effect on B: {gain.mean():+.5f} 95% [{lo:+.5f}, {hi:+.5f}]')
    ok = (prec == prec and prec >= 0.65 and net >= 3)
    print(f'\n  bar (precision >= 0.65 and net >= +3 on held-out): {"PASSES" if ok else "FAILS"}')


if __name__ == '__main__':
    main()
