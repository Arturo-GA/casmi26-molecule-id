"""Tabla resumen de results/metrics.json."""
import json
from pathlib import Path

m = json.loads((Path(__file__).parent / 'results' / 'metrics.json').read_text(encoding='utf-8'))
print(f"motor: {m['engine']}  semilla {m['seed']}  duracion {m.get('elapsed_seconds')} s")
print(f"{'panel':20s} {'modo':5s} {'n':>4s} {'MRR@25':>7s} {'IC95':>15s} {'top1':>6s} {'vent.':>6s} {'ISO':>6s} {'cand':>5s} {'isoN':>5s} {'err=F':>6s}  rangos 1/2/3/4-25/>25/aus")
for panel, v in m.items():
    if not isinstance(v, dict):
        continue
    for mode in ('LEAK', 'C1', 'C2'):
        if mode not in v:
            continue
        s = v[mode]
        b = s['rank_buckets']
        same = s['errors_with_same_formula_winner']
        print(f"{panel:20s} {mode:5s} {s['n']:4d} {s['mrr25']:7.3f} {str(s['mrr25_ci95']):>15s} {s['hit1']:6.3f} "
              f"{s['in_mass_window']:6.3f} {s['iso_mrr25']:6.3f} {s['candidates_median']:5.0f} {s['iso_candidates_median']:5.0f} "
              f"{(same if same is not None else float('nan')):6.3f}  " + '/'.join(str(x) for x in b.values()))
    print(f"{'':20s} elegibles {v['eligible_structures']}  LB_pred {v.get('lb_pred')}")
