"""E2 / EXTLIB-T3: contracts of the replica against its sources (run before run.py; log in check_contracts.log).

    .venv/Scripts/python.exe -I -B -X utf8 experiments/extlib_tier3_20261126/check_contracts.py

Text contracts against the decoded 0.509 cells (scratchpad w1/public_base/ishan), the FIX3 notebook and build.py; numeric
contracts of common_t3 against cell_29's calc_cosine (its source text, executed as a pure function), a2 gates.veto_mass and
tools/metric_key.py; data contracts on R10b (ExtLib changes, truth ranks) and on the E180X sets (sizes in the R10b audit).
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common_t3 as T  # noqa: E402

SCR = Path(r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\w1\public_base\ishan')
FIX3_NB = ROOT / 'submissions/hr_exactmass_0495/kernel_v_0509_gen_fix3/casmi26-v-gen-fix3-0509.ipynb'
R10B = ROOT / 'experiments/r10b_external_np_0501'
OUT = R10B / 'outputs/raw0501_runpod_l40s_fp16_empty_pool_v2'
MB = ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
POOL_META = ROOT / 'experiments/g0_remaining_catalogues_20261116/data/assets/casmi26-v2-pool/pool_meta.parquet'
NAT = ROOT / 'experiments/g0_remaining_catalogues_20261116/data/np/natural_products.parquet'
T0 = time.time()
results = []


def check(name, ok, detail=''):
    results.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300]))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}"[:400], flush=True)


def src_of(path):
    return Path(path).read_text(encoding='utf-8')


def main():
    c29 = src_of(SCR / 'cell_29.py')
    # ---- A. ExtLib cell constants and code the replica relies on
    for snip in ['TAU = 0.80', 'TIER2_TAU = 0.72', 'K_PEAKS = 4', 'LIB_TAU = 0.90', 'tol = q_prec * 10e-6 + 0.002',
                 'def calc_cosine(qm, qi, rm, ri, tol=0.015):', 'return abs(em - M) <= max(0.003, 10e-6 * M)',
                 'ok = (m > 0) & (it > 0) & (m <= prec + 0.5)', 'prec = nm + (1.007276 * mode)',
                 "mode = 1 if 'pos' in str(row.ion_mode).lower() else -1", 'if n_matched >= K_PEAKS and cos > best_match[0]:',
                 "mb_df = mb_df[(~mb_df.is_casmi_subset.astype(bool)) & mb_df.smiles.notna()]", 'if len(mz_p) < 3:',
                 'if lib_max.get(mid, 0.0) >= LIB_TAU:', 'order = np.argsort([r[1] for r in refs], kind=\'stable\')',
                 'if _a in _ADD and _p > 0:', '# no usable adduct: keep the original behaviour']:
        check(f'cell_29 contains: {snip[:70]}', c29.count(snip) >= 1)
    m = re.search(r"_ADD = (\{.*?\})\n", c29, re.S)
    add = eval(m.group(1)) if m else None    # literal dict of floats in the cell text
    check('cell_29 _ADD table == common_t3.ADD', add is not None and add.keys() == T.ADD.keys() and all(abs(add[k] - T.ADD[k]) < 1e-12 for k in add))
    # ---- B. the FIX3 notebook (what was submitted, 58860995) carries the B1 mass and the same thresholds
    nb = json.loads(FIX3_NB.read_text(encoding='utf-8'))
    code = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    ext = [s for s in code if 'APEX OVERLAY: DUAL-BAND EXTERNAL SPECTRAL LIBRARY' in s]
    check('FIX3 notebook: one ExtLib cell', len(ext) == 1)
    e = ext[0] if ext else ''
    check('FIX3 ExtLib: neutral mass from the SMILES (nm = _mb_nm(row))', 'nm = _mb_nm(row)' in e and '_mbW(m)' in e)
    check('FIX3 ExtLib: thresholds unchanged', all(s in e for s in ['TAU = 0.80', 'TIER2_TAU = 0.72', 'K_PEAKS = 4', 'LIB_TAU = 0.90']))
    check('FIX3 ExtLib: NIST rows of source A dropped', "str.contains('NIST', case=False)" in e)
    # ---- order of the late layers in the FIX3 notebook
    marks = [('ExtLib', 'APEX OVERLAY: DUAL-BAND'), ('P5 tail', 'H-A-130 s5: P5 tail fix'), ('FR 3-25', 'Arsokan fp5'),
             ('APRIOR', 'APRIOR - adduct-pattern prior'), ('UNIQ', '_UNIQ_NOTEBOOK = True'), ('NPX', 'NPX - learned natural-product'),
             ('E180X', 'E180X - synthetic-library'), ('VT', 'VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0)'), ('GEN', 'GEN-INSERT')]
    pos = {}
    for name, mk in marks:
        hit = [i for i, s in enumerate(code) if mk in s]
        pos[name] = hit[0] if len(hit) == 1 else None
    seq = [pos[n] for n, _ in marks]
    check('FIX3 order ExtLib < P5 < FR < APRIOR < UNIQ < NPX < E180X < VT < GEN', all(x is not None for x in seq) and seq == sorted(seq), pos)
    # ---- what the later layers do to ranks 1-3 (text of the decoded cells and of our GEN cell)
    c37, c39, c41, c49 = (src_of(SCR / f'cell_{i}.py') for i in (37, 39, 41, 49))
    vt_core = src_of(SCR / 'vt' / 'vt_core.py')
    gen = src_of(ROOT / 'submissions/hr_exactmass_0495/gen_cell.py')
    check('P5 tail keeps ranks 1-2 byte for byte', 'ranks 1-2 stay byte for byte' in c37)
    check('FR 3-25 locks ranks 1-2 (_F3_KEEP = 2)', '_F3_KEEP = 2 ' in c39)
    check('APRIOR keeps rank 1 and writes submission_pre_aprior.csv', '_AP_KEEP1 = True' in c41 and 'submission_pre_aprior.csv' in c41)
    check("VT rule: fill block from rank 3 (fill [3, 8]), stratum notrestpos", "'fill': [3, 8]" in c49 and "'strat': 'notrestpos'" in c49)
    check('vt_core.merge: block placed after the pipeline ranks 1-2', 'for x in L[:2]:' in vt_core and 'head + block +' in vt_core)
    check('GEN: inserts at rank 2', "return ([lst[0], g[0]] + lst[1:])[:25], 'inserted'" in gen)
    check('GEN restpos: a list changed after submission_before_vt.csv is excluded (vt = x != s)', 'vt = x != s' in gen and 'submission_before_vt.csv' in gen)
    build = json.loads((FIX3_NB.parent / 'BUILD.json').read_text(encoding='utf-8'))
    check('FIX3 BUILD: GEN stratum restpos, tau 0.7, 32 samples', build.get('gen_stratum') == 'restpos' and build.get('gen') == 0.7 and build.get('gen_samples') == 32)
    c47 = src_of(SCR / 'cell_47.py')
    check('E180X sets: pool_meta src >= 2 and natural_products ik14/scorer_key', 'pm.loc[pm["src"] >= 2, "key"]' in c47 and '("ik14", "scorer_key")' in c47)
    # ---- C. cosine: cell_29's own function (source text executed as a pure function) against the copy
    lines = c29.splitlines()
    i0 = next(i for i, l in enumerate(lines) if l.startswith('    def calc_cosine('))
    i1 = next(i for i in range(i0 + 1, len(lines)) if lines[i].strip() and not lines[i].startswith('        '))
    ns = {'np': np}
    exec(compile('\n'.join(l[4:] for l in lines[i0:i1]), 'cell_29_calc_cosine', 'exec'), ns)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(300):
        nq, nr = rng.integers(1, 40), rng.integers(3, 40)
        base = np.sort(rng.uniform(50, 500, max(nq, nr)))
        qm = np.sort(base[:nq] + rng.normal(0, 0.008, nq)); rm = np.sort(base[:nr] + rng.normal(0, 0.008, nr))
        qi, ri = rng.uniform(0.001, 1, nq), rng.uniform(0.001, 1, nr)
        a, b = ns['calc_cosine'](qm, qi, rm, ri), T.cosine(qm, qi, rm, ri)
        diffs.append(abs(a[0] - b[0]) + abs(a[1] - b[1]))
    check('cosine copy == cell_29 calc_cosine on 300 random pairs', max(diffs) == 0.0, f'max diff {max(diffs)}')
    # ---- D. veto mass against a2 gates.veto_mass (NP examples, hidden convention)
    sys.path.insert(0, str(ROOT / 'experiments/a2_diez_aductos_20261124'))
    import gates as G  # noqa: E402
    import pyarrow.parquet as pq  # noqa: E402
    npx = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz'],
                        filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    d = T.with_convention(npx, 'hidden')
    bad = 0
    for k, g in d.groupby('inchikey14', sort=False):
        a = T.veto_mass(list(g.adduct), list(g.prec))
        b = G.veto_mass(g)
        bad += not ((np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9)
    check('veto_mass copy == a2 gates.veto_mass on the 250 NP examples', bad == 0, f'{bad} differ')
    hidden_ok = np.allclose(d.prec - npx.precursor_mz.astype(float), np.where(npx.ionization_mode.eq('positive'), -T.E_MASS, 0.0))
    check('hidden convention: positive precursors - 0.00054858', hidden_ok)
    # ---- E. metric key against tools/metric_key.py (R10b truths)
    sys.path.insert(0, str(ROOT / 'tools'))
    import metric_key as MK  # noqa: E402
    lab = pd.DataFrame(json.load(open(R10B / 'panel/labels/all_labels.json', encoding='utf-8')))
    smp = lab.sample(200, random_state=0)
    check('metric_key copy == tools/metric_key on 200 R10b truths', all(T.metric_key(s) == MK.metric_key(s) for s in smp.smiles))
    check('R10b label key == metric_key(label smiles) on the sample', all(T.metric_key(s) == k for s, k in zip(smp.smiles, smp.key)))
    # ---- F. R10b: ExtLib changes of ranks 1-2 (pre_apex_extlib -> pre_aprior) against the ExtLib audits
    pre = dict(pd.read_csv(OUT / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
    apr = dict(pd.read_csv(OUT / 'submission_pre_aprior.csv', dtype=str, keep_default_na=False).values)
    ch = sum(pre[m_].split(';')[:2] != apr[m_].split(';')[:2] for m_ in pre)
    ch1 = sum(pre[m_].split(';')[0] != apr[m_].split(';')[0] for m_ in pre)
    aud = json.load(open(OUT / 'batch_audits.json', encoding='utf-8'))
    exp = sum(v['audits']['apex_extlib_audit.json']['promoted'] + v['audits']['apex_extlib_audit.json']['tier2_moved'] for v in aud.values())
    exp1 = sum(v['audits']['apex_extlib_audit.json']['promoted'] for v in aud.values())
    check('R10b: lists with ranks 1-2 changed by ExtLib == promoted + tier2_moved of the audits', ch == exp, f'{ch} vs {exp} (rank 1: {ch1} vs {exp1})')
    # ---- G. R10b: truth ranks from the evidence keys == per_query.csv
    ev = pd.read_parquet(OUT / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key'])
    kmap = {(a, b): c for a, b, c in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
    sub = dict(pd.read_csv(OUT / 'submission.csv', dtype=str, keep_default_na=False).values)
    pq_ = pd.read_csv(OUT / 'evaluation/per_query.csv').set_index('molecule_id')
    tk = dict(zip(lab.molecule_id, lab.key))
    mism = 0
    for m_, s in sub.items():
        keys = [kmap[(m_, x)] for x in s.split(';')]
        r = T.truth_rank(keys, tk[m_])
        r0 = pq_.loc[m_, 'rank']
        mism += not ((r is None and not np.isfinite(r0)) or (r is not None and np.isfinite(r0) and int(r0) == r))
    check('R10b: truth rank from evidence metric keys == evaluation/per_query.csv', mism == 0, f'{mism} differ of {len(sub)}')
    # ---- H. MassBank source B: 124,160 references as in EXTLIB-MB and the FIX3 smoke test
    refs, info = T.load_massbank_b1(MB)
    check('MassBank B1: 124,160 references', info['refs'] == 124160, info)
    # ---- I. E180X sets: sizes equal to the base's own audit in R10b (same tables as on Kaggle)
    ta, tb, inf = T.e180x_sets(ROOT / 'data/train.parquet', POOL_META, NAT)
    want = {k: aud['batch_000']['audits']['e180x_audit.json'][k] for k in ('e180', 'other', 'natural', 'tier_a', 'tier_b')}
    check('E180X sets: sizes == R10b e180x_audit (pool_meta + natural_products local copies)', inf == want, f'{inf} vs {want}')
    n_ok = sum(r['ok'] for r in results)
    print(f'{n_ok}/{len(results)} contracts pass ({time.time() - T0:.1f} s)', flush=True)
    (HERE / 'check_contracts.json').write_text(json.dumps(dict(results=results, passed=n_ok, total=len(results),
                                                                seconds=round(time.time() - T0, 1)), indent=1), encoding='utf-8')
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == '__main__':
    main()
