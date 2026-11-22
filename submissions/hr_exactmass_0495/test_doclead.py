"""Local test of the DOCLEAD probe: the patched public final-layer function (pxm_merge) against the original one, on
the candidate evidence of a real Kaggle smoke run and the public pool documentation table.

1. DL_MU = 0: output identical to the original function.
2. DL_MU > 0 with the real library gate: identical too in smoke (the 12 visible molecules are library hits).
3. DL_MU > 0 with the gate opened: only leaders move; each new leader was among the first DL_K of the base order, has a
   documentation record and no public reference spectra; the old leader is at rank 2; candidate sets unchanged.
4. No documentation table or no evidence: nothing moves.

usage: .venv/Scripts/python.exe -I -X utf8 -B submissions/hr_exactmass_0495/test_doclead.py <run> <kernel_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT / 'research/review_20261120/public'
POPDIR = ROOT / 'research/external/pubchem_popularity_prior'
MARK = '# ---- run (everything above is definitions) ----'


def defs(nb_path):
    nb = json.loads(Path(nb_path).read_text(encoding='utf-8'))
    for c in nb['cells']:
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if c['cell_type'] == 'code' and 'def pxm_merge(' in s:
            assert MARK in s
            return s.split(MARK)[0]
    raise AssertionError('final-layer cell not found')


def namespace(code, **over):
    ns = dict(POP_W=0.12, SPEC_W=0.12, NP_W=0.12, LIB_HIT_GATE=0.78, PIN_OLD_LEADER=True, MASS_PEN={})
    exec(compile(code, 'final_layer', 'exec'), ns)
    ns.update(over)
    return ns


def main():
    run, kdir = sys.argv[1], sys.argv[2]
    build = json.loads((HERE / kdir / 'BUILD.json').read_text(encoding='utf-8'))
    base_dir, base_nb = {'kozykappa_0501': ('kozykappa_casmi26-0501-0502-e180x-npx', 'casmi26-0501-0502-e180x-npx.ipynb'),
                         'taeyangg4_0495': ('taeyangg4_casmi26-lb-0-495-network-fr-p5-tail', 'casmi26-lb-0-495-network-fr-p5-tail.ipynb')}[build['base']]
    new_code = defs(next((HERE / kdir).glob('*.ipynb')))
    old_code = defs(PUBLIC / base_dir / base_nb)
    assert 'DL_MU' in new_code and 'DL_MU' not in old_code
    nf = pd.read_parquet(HERE / 'kaggle_out' / run / 'neural_candidate_features.parquet')
    nf = nf[nf.processed.astype(bool)] if 'processed' in nf.columns else nf
    ev, lists, lib = {}, [], {}
    for mid, g in nf.groupby('molecule_id', sort=False):
        order = np.argsort(-g['neural_score'].to_numpy(), kind='stable')
        nr = np.empty(len(g), dtype=int)
        nr[order] = np.arange(1, len(g) + 1)
        ev[str(mid)] = {s: (int(b), int(n), k) for s, b, n, k in zip(g['smiles'], g['baseline_rank'], nr, g['metric_key'])}
        lists.append((str(mid), ';'.join(g.sort_values('baseline_rank', kind='stable').smiles)))
        lib[str(mid)] = float(g.library_max.max())
    frame = pd.DataFrame(lists, columns=['molecule_id', 'smiles'])
    old = namespace(old_code, LIB_MAX=dict(lib))
    pop_map, spec_map, np_map = old['_load_pop_prior'](ROOT, POPDIR)
    assert len(pop_map) > 100000

    def run_fn(ns, **kw):
        rows, counts = ns['pxm_merge'](frame, frame, frame, pop_map=kw.get('pop', pop_map), spec_map=spec_map, np_map=np_map,
                                       nf_evidence=kw.get('ev', ev))
        return {m: l for m, l in rows}, counts

    ref, _ = run_fn(old)
    a, ca = run_fn(namespace(new_code, LIB_MAX=dict(lib), DL_MU=0.0))
    assert a == ref and 'doclead_moves' not in ca
    print(f'1. PASS DL_MU = 0: identical to the original final layer on {len(ref)} molecules')
    b, cb = run_fn(namespace(new_code, LIB_MAX=dict(lib)))
    hits = sum(v >= 0.78 for v in lib.values())
    assert b == ref or hits < len(lib)
    print(f"2. PASS real library gate ({hits} of {len(lib)} molecules are library hits): moves {cb.get('doclead_moves', 0)}, "
          f"eligible {cb.get('doclead_eligible', 0)}, identical to the original: {b == ref}")
    open_ref, _ = run_fn(namespace(old_code, LIB_MAX={}))
    ns = namespace(new_code, LIB_MAX={})
    c, cc = run_fn(ns)
    moved = [m for m in c if c[m] != open_ref[m]]
    assert cc.get('doclead_errors', 0) == 0 and len(moved) == cc.get('doclead_moves', 0)
    for m in moved:
        new_l, old_l = c[m], open_ref[m]
        assert sorted(new_l) == sorted(old_l) and new_l[0] != old_l[0] and new_l[1] == old_l[0], m
        assert new_l[2:] == [x for x in old_l[1:] if x != new_l[0]], m          # the rest keeps the public order
        br, _, k = ev[m][new_l[0]]
        assert br <= ns['DL_K'] and k in pop_map and not float(spec_map.get(k, 0.0)) > 0 and ev[m][old_l[0]][2] in pop_map, m
        assert pop_map[k] > pop_map[ev[m][old_l[0]][2]], m                      # a move needs more documentation than the leader
    print(f"3. PASS gate opened: {len(moved)} of {len(c)} leaders move (eligible {cc.get('doclead_eligible', 0)}); new leader within the first "
          f"{ns['DL_K']} of the base order, documented, without public reference spectra; old leader at rank 2; sets and the rest of the order unchanged")
    for m in moved[:4]:
        k_new, k_old = ev[m][c[m][0]][2], ev[m][open_ref[m][0]][2]
        print(f'     {m}: pop {pop_map[k_old]:.1f} (base rank {ev[m][open_ref[m][0]][0]}) -> {pop_map[k_new]:.1f} (base rank {ev[m][c[m][0]][0]})')
    # 3b. forced case: in every list the candidate of base rank 3 gets a large documentation record and no reference flag
    forced_pop, forced_spec = dict(pop_map), dict(spec_map)
    expect = {}
    for m, info in ev.items():
        lead = open_ref[m][0]
        third = [s for s, (br, _, _) in info.items() if br == 3]
        if not third or info[lead][2] not in pop_map or third[0] == lead:
            continue
        forced_pop[info[lead][2]] = 1.0
        forced_pop[info[third[0]][2]] = 20.0
        forced_spec[info[third[0]][2]] = 0
        expect[m] = third[0]
    ns_f = namespace(new_code, LIB_MAX={})
    rows_f, cf = ns_f['pxm_merge'](frame, frame, frame, pop_map=forced_pop, spec_map=forced_spec, np_map=np_map, nf_evidence=ev)
    ref_f, _ = namespace(old_code, LIB_MAX={})['pxm_merge'](frame, frame, frame, pop_map=forced_pop, spec_map=forced_spec, np_map=np_map, nf_evidence=ev)
    ref_f = {m: l for m, l in ref_f}
    got = {m: l for m, l in rows_f}
    n_ok = 0
    for m, s in expect.items():
        # 0.25 * (20 - 1) / 20 = 0.2375 beats the largest possible deficit of a rank-3 candidate (0.25 - 1/6 + 0.25/4 = 0.146)
        assert got[m][0] == s and got[m][1] == ref_f[m][0] and sorted(got[m]) == sorted(ref_f[m]), m
        assert got[m][2:] == [x for x in ref_f[m][1:] if x != s], m
        n_ok += 1
    assert n_ok >= 5 and cf.get('doclead_moves', 0) >= n_ok and cf.get('doclead_errors', 0) == 0
    print(f"3b. PASS forced documentation gap: {n_ok} of {len(expect)} leaders move to the rank-3 candidate, old leader at rank 2, rest in the public order")
    d, cd = run_fn(namespace(new_code, LIB_MAX={}), pop={})
    e, ce = run_fn(namespace(new_code, LIB_MAX={}), ev={})
    assert cd.get('doclead_moves', 0) == 0 and ce.get('doclead_moves', 0) == 0
    print('4. PASS without a documentation table or without evidence nothing moves')
    # 5. the tier block (inside _pxm_main in the notebook): executed here on the 12 397 candidates of the R10 exports
    full = ''.join(c['source']) if isinstance((c := next(x for x in json.loads(next((HERE / kdir).glob('*.ipynb')).read_text(encoding='utf-8'))['cells']
                                                         if 'def pxm_merge(' in (''.join(x['source']) if isinstance(x['source'], list) else x['source'])))['source'], list) else c['source']
    if '# -- DOCLEAD tier' not in full:
        print('5. SKIPPED (notebook built without --doclead-tier)')
        return
    import textwrap
    import time
    a = full.index('    # -- DOCLEAD tier')
    b = full.index("    rep['doclead_tier'] = DL_TIER_INFO")
    block = textwrap.dedent(full[a:b])
    r10 = pd.read_parquet(ROOT / 'experiments/r10_r8_confirmation_0479_gpu/output/neural_candidate_features.parquet',
                          columns=['molecule_id', 'smiles', 'metric_key', 'baseline_rank'])
    ev10 = {str(m): {s: (int(br), 1, k) for s, br, k in zip(g.smiles, g.baseline_rank, g.metric_key)} for m, g in r10.groupby('molecule_id', sort=False)}
    ns5 = dict(np=np, INPUT=POPDIR, evidence_by_mid=ev10, pop_map=dict(pop_map), spec_map=dict(spec_map), DL_TIER=True)
    t0 = time.time()
    exec(compile(block, 'tier_block', 'exec'), ns5)
    info = ns5['DL_TIER_INFO']
    assert info['status'] == 'applied', info
    added = {k: v for k, v in ns5['pop_map'].items() if k not in pop_map}
    assert len(added) == info['found'] > 1000 and all(k in ns5['spec_map'] for k in added)
    assert all(ns5['pop_map'][k] == pop_map[k] for k in list(pop_map)[:50000])                 # pool records are never overwritten
    sys.path.insert(0, str(ROOT / 'experiments/exactmass_prod_20261121'))
    import p17_r10_pop as P17                                                                   # independent lookup written for the R10 analysis
    want = {k for ci in ev10.values() for (_, _, k) in ci.values() if k not in pop_map}
    ref_t = P17.tier_pop(want)
    assert set(ref_t) == set(added) and max(abs(ref_t[k] - added[k]) for k in added) < 1e-9
    print(f"5. PASS tier block on the R10 candidates: {info['wanted']} keys outside the pool table, {info['found']} found in the PubChem tier in "
          f"{time.time() - t0:.0f} s; values equal to the independent lookup; pool records untouched; "
          f"{sum(ns5['spec_map'][k] > 0 for k in added)} of the added keys carry the spectral-library flag")
    ns6 = dict(np=np, INPUT=ROOT / 'tools', evidence_by_mid=ev10, pop_map=dict(pop_map), spec_map=dict(spec_map), DL_TIER=True)
    exec(compile(block, 'tier_block', 'exec'), ns6)
    assert ns6['DL_TIER_INFO']['status'] == 'no tier arrays' and ns6['pop_map'] == pop_map
    print('6. PASS without the tier arrays the maps stay as they were')


if __name__ == '__main__':
    main()
