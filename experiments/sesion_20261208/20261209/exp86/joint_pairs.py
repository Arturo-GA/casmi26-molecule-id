"""EXP86c: joint inference on sister pairs (label-free construction, labels only to evaluate).

(ii) Coherent promotion: for query A with sisters B (link mod, dir), a candidate a in A's top-5 is
'coherent' if some b in B's top-K satisfies children(b, mod, dir) contains a. Pair score =
1/rank_A(a) + 1/rank_B(b), summed over sisters (multi-sister support). If the best coherent
candidate is not A's first place and its score beats the first place's coherent score by a margin,
promote it to first place. Variants by K and margin. Control: sisters replaced by random queries.
Strict reading: count first places gained/lost per panel; CIeaD must not lose.
"""
import json, random, sys
from pathlib import Path
from collections import defaultdict

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from siblings import PANELS, children, canonical  # noqa: E402

L = pd.read_csv(HERE / 'links.csv')
DATA = {}
for name, (folder, results) in PANELS.items():
    labels = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((folder / 'labels.json').read_bytes())}
    base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    DATA[name] = (labels, {m: s.split(';') for m, s in base.items()})

CH = {}


def kids(smi, mod, d):
    key = (smi, mod, d)
    if key not in CH:
        CH[key] = set(children(smi, mod, d))
    return CH[key]


def coherent_scores(lists, q, sisters, KA, KB):
    qa = [canonical(x) for x in lists[q][:KA]]
    sc = defaultdict(float)
    for s, mod, d in sisters:
        for jb, b in enumerate(lists[s][:KB]):
            ks = kids(b, mod, d)
            for ia, a in enumerate(qa):
                if a in ks:
                    sc[ia] += 1 / (ia + 1) + 1 / (jb + 1)
    return sc


def evaluate(KA, KB, margin, control, seed=8603):
    rng = random.Random(seed)
    res = {}
    for name, (labels, lists) in DATA.items():
        mids = list(lists)
        gain = loss = changed = 0
        for q in mids:
            sub = L[(L.panel == name) & (L.q == q)]
            if sub.empty:
                continue
            sis = [(r.s, r.mod, r.dir) for r in sub.itertuples()]
            if control:
                sis = [(rng.choice([m for m in mids if m not in (q, s)]), mod, d) for s, mod, d in sis]
            sc = coherent_scores(lists, q, sis, KA, KB)
            if not sc:
                continue
            best = max(sc, key=sc.get)
            if best == 0 or sc[best] < sc.get(0, 0) + margin:
                continue
            changed += 1
            truth = labels[q]
            new_first = canonical(lists[q][best])
            old_first = canonical(lists[q][0])
            gain += new_first == truth
            loss += old_first == truth
        res[name] = dict(changed=changed, first_gain=gain, first_loss=loss)
    return res


out = []
for KA in (3, 5):
    for KB in (1, 3, 5):
        for margin in (0.0, 0.5, 1.0):
            r = evaluate(KA, KB, margin, False)
            c = evaluate(KA, KB, margin, True)
            row = dict(KA=KA, KB=KB, margin=margin, real=r, control=c)
            out.append(row)
            print(KA, KB, margin, 'REAL', r, '| CTRL', c, flush=True)
(HERE / 'joint_pairs.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
