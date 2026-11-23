"""FRIGID-BENCH addendum C: FRIGID conditioned on the MIST-FT fingerprints (m050 = weight mix, m100 = full fine-tune).

    .venv/Scripts/python.exe -X utf8 experiments/frigid_bench_20261123/score_frigid_mistft.py
Per variant and stratum (held-out enveda-180 = molecules no model saw: the class-3 proxy; natural-product examples split
by whether the molecule is in MassSpecGym train, i.e. memory of the public checkpoint): exact structure first / in the
first 10, similarity of the input fingerprint to the truth, and the gates on the similarity of the first generated
structure to the INPUT fingerprint (never to the answer). Truth stays on this PC. Writes results/score_frigid_mistft.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def wilson(k, n):
    if n == 0:
        return [float('nan')] * 2
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def main():
    truth = pd.read_parquet(HERE / 'private' / 'frigid_truth.parquet').set_index('molecule_id')
    seen = pd.read_parquet(HERE / 'private' / 'mist_seen.parquet').set_index('molecule_id').in_msg_train
    inp = pd.read_parquet(HERE / 'payload' / 'gen_in_mistft.parquet')
    bits = {(r.molecule_id, r.variant): set(r.fp_bits) for r in inp.itertuples(index=False)}
    heavy = pd.read_parquet(HERE / 'payload' / 'frigid_in.parquet').set_index('molecule_id').heavy_atoms
    rows = []
    for l in (HERE / 'results' / 'gen_out_mistft.jsonl').read_text().splitlines():
        j = json.loads(l)
        t = truth.loc[j['molecule_id']]
        preds = [p for p in j['preds'] if p[3]] or j['preds']
        keys = [p[4] for p in preds]
        rank = keys.index(t.ik14) + 1 if t.ik14 in keys else 0
        tb, ib = set(t.true_bits), bits[(j['molecule_id'], j['variant'])]
        stratum = 'e180 (no model saw them)' if t.group == 'e180' else ('np in MassSpecGym train (memory)' if bool(seen.get(j['molecule_id'], False)) else 'np NOT in MassSpecGym train')
        rows.append(dict(molecule_id=j['molecule_id'], variant=j['variant'], stratum=stratum, rank=rank, heavy=int(heavy[j['molecule_id']]), fp_tani=len(tb & ib) / max(len(tb | ib), 1),
                         top_sim_input=preds[0][2] if preds else np.nan, has_formula=j['formula_ok'] > 0, seconds=j['seconds'], error=j.get('error')))
    r = pd.DataFrame(rows)
    print('rows', len(r), '| errors', int(r.error.notna().sum()), '| seconds per row: median', float(r.seconds.median()), 'mean', round(float(r.seconds.mean()), 1))
    out = {}
    for variant, dv in r.groupby('variant', sort=False):
        print(f'\n#### input fingerprint: {variant}')
        for s, d in dv.groupby('stratum'):
            n = len(d)
            k1, k10 = int((d['rank'] == 1).sum()), int(((d['rank'] >= 1) & (d['rank'] <= 10)).sum())
            res = dict(n=n, fp_tanimoto=float(d.fp_tani.mean()), top1=k1 / n, top1_ci=wilson(k1, n), top10=k10 / n, gates={})
            line = f"  {s:34s} n {n:3d} | fingerprint vs truth {d.fp_tani.mean():.3f} | exact first {k1 / n:.1%} [{res['top1_ci'][0]:.1%},{res['top1_ci'][1]:.1%}] | in first 10 {k10 / n:.1%} | gates:"
            for tau in (0.6, 0.7, 0.8, 0.9):
                g = d[(d.top_sim_input >= tau) & d.has_formula]
                hit = int((g['rank'] == 1).sum())
                res['gates'][str(tau)] = dict(coverage=len(g) / n, hits=hit, n=len(g), precision=hit / max(len(g), 1))
                line += f" >={tau}: {hit}/{len(g)} ({len(g) / n:.0%})"
            out[f'{variant}|{s}'] = res
            print(line)
        e = dv[dv.stratum.str.startswith('e180')]
        print('   enveda-180 by fingerprint quality (exact first): ' + ' | '.join(
            f"[{lo},{hi}): {int((e[(e.fp_tani >= lo) & (e.fp_tani < hi)]['rank'] == 1).sum())}/{int(((e.fp_tani >= lo) & (e.fp_tani < hi)).sum())}" for lo, hi in ((0, .4), (.4, .5), (.5, .6), (.6, .75), (.75, 1.01))))
        print('   enveda-180 by size (exact first): ' + ' | '.join(
            f"<= {h} heavy atoms: {int((e[e.heavy <= h]['rank'] == 1).sum())}/{int((e.heavy <= h).sum())}" for h in (20, 25, 30, 99)))
    a = r[(r.variant == 'm050') & r.stratum.str.startswith('e180')].set_index('molecule_id')['rank']
    b = r[(r.variant == 'm100') & r.stratum.str.startswith('e180')].set_index('molecule_id')['rank'].reindex(a.index)
    both, only_a, only_b = int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b != 1)).sum()), int(((a != 1) & (b == 1)).sum())
    print(f'\nenveda-180, exact first: both fingerprints {both} | only m050 {only_a} | only m100 {only_b} | either {both + only_a + only_b} of {len(a)}')
    out['e180_overlap'] = dict(both=both, only_m050=only_a, only_m100=only_b, n=int(len(a)))
    (HERE / 'results' / 'score_frigid_mistft.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
