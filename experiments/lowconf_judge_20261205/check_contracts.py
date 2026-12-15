"""Contracts for LOWCONF_JUDGE_20261205 outputs (run after run.py).

1. summary.json has the three bases and every judge / control variant of the protocol.
2. The rule stored in summary.json is recomputed from the stored numbers and matches.
3. deltas.csv has P-S1, P-S2, P-MIX, F1-S2, F2-S2, F2-S1 and ALL for every variant.
4. Base A inside U reproduces the base MRRs that sigbench reported for the full base (Enmienda 1:
   P-S2 0.890, F1-S2 0.993, F2-S2 0.882, P-S1 0.598; tolerance 0.002).
Also prints, as information, the chosen P configuration and the unweighted share of gated P lists.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / 'results' / 'summary.json'))
D = pd.read_csv(HERE / 'results' / 'deltas.csv')
ok = True


def check(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg)
    ok &= bool(cond)


need = ['J2', 'J0', 'J2_s45', 'J2shuf_11', 'J2shuf_12', 'gauss_21', 'gauss_22', 'gauss_23',
        'J2_randgate_31', 'J2_randgate_32', 'J2_randgate_33']
for b in 'ABC':
    check(b in S['bases'], f'base {b} present')
    for v in need:
        check(v in S['bases'][b]['variants'], f'{b}:{v} present')

vC = S['bases']['C']['variants']
rule = {
    'a_PS1_ge_-0.002': vC['J2']['PS1']['delta'] >= -0.002,
    'b_mix_ge_0.010_lo_gt_0': vC['J2']['mix']['delta'] >= 0.010 and vC['J2']['mix']['lo'] > 0,
    'c_gauss_le_0.003': all(vC[f'gauss_{s}']['mix']['delta'] <= 0.003 for s in (21, 22, 23)),
    'd_rep45_gt_0': vC['J2_s45']['mix']['delta'] > 0,
}
rule['PASS'] = all(rule.values())
check(rule == S['rule_baseC_J2'], f'rule recomputed {rule}')

keys = {('P', 'S1'), ('P', 'S2'), ('P', 'MIX'), ('F1', 'S2'), ('F2', 'S2'), ('F2', 'S1'), ('ALL', '')}
D['scenario'] = D['scenario'].fillna('')
for name, sub in D.groupby('name'):
    have = set(zip(sub.panel, sub.scenario))
    check(keys <= have, f'{name}: all panels present')

ref = {'PS2': 0.890, 'F1S2': 0.993, 'F2S2': 0.882, 'PS1': 0.598}
bm = S['bases']['A']['base_mrr']
for k, v in ref.items():
    check(abs(bm[k] - v) <= 0.002, f'base A {k} {bm[k]:.4f} vs sigbench {v}')

for b in 'ABC':
    v = S['bases'][b]['variants']['J2']
    print(f'INFO {b}: chosen q {v["chosen_for_P"][0]}, lam {v["chosen_for_P"][1]}, unweighted share of the 500 P lists '
          f'gated {v["gated_frac_P"]:.3f} (the 0.16/0.84 weighted share is the one fixed at q)')

print('ALL CONTRACTS PASS' if ok else 'SOME CONTRACTS FAILED')
sys.exit(0 if ok else 1)
