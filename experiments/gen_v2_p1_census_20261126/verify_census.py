"""E3 / GEN v2 - independent re-count of the P1 census (verifies census.py, run 20261126T020526Z). CPU, one thread.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\gen_v2_p1_census_20261126\\verify_census.py

Written after the census ran, by a second session, to check it with different code paths (pandas groupby instead of
bincount, ranks taken three ways, power by direct search). Does not modify census outputs. Writes only
runs/<UTC>_verify/{verify.json, execution.log}. Loads no model weights; no network, no GPU, no Kaggle.
"""
import os

for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, RDLogger, rdBase  # noqa: E402
from scipy import stats  # noqa: E402

RDLogger.DisableLog('rdApp.*')
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RUN = HERE / 'runs' / f'{STAMP}_verify'
T0 = time.monotonic()
LOG = []
R10B_OUT = ROOT / 'experiments' / 'r10b_external_np_0501' / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
P = dict(
    train=ROOT / 'data' / 'train.parquet',
    keys=ROOT / 'experiments' / 'b0_e00_metric_key' / 'results' / 'metric_keys.parquet',
    msg_json=ROOT / 'experiments' / 'r10_r8_confirmation_0479_gpu' / 'cache' / 'msg_excluded_keys.json',
    mist_ref=ROOT / 'experiments' / 'frigid_bench_20261123' / 'results' / 'mist' / 'mist_ref_keys.parquet',
    mist_slim=ROOT / 'experiments' / 'mist_ft_20261123' / 'payload' / 'mist_slim.parquet',
    pool=ROOT / 'research' / 'external' / 'pubchem_popularity_prior' / 'pool_popularity.csv',
    r10b_labels=ROOT / 'experiments' / 'r10b_external_np_0501' / 'panel' / 'labels' / 'all_labels.json',
    r10b_evidence=R10B_OUT / 'final_candidate_evidence.parquet',
    r10b_pre=R10B_OUT / 'submission_pre_apex_extlib.csv',
    r10b_lists=ROOT / 'experiments' / 'gen_insert_20261123' / 'private' / 'lists_R.parquet',
    r10b_forms=ROOT / 'experiments' / 'gen_insert_20261123' / 'private' / 'formulas_R.parquet',
    r10b_test=ROOT / 'experiments' / 'mist_ft_20261123' / 'payload' / 'R_test.parquet',
)
CENSUS = HERE / 'results' / 'census.json'
POWER = HERE / 'results' / 'power.json'
P1KEYS = HERE / 'results' / 'p1_keys.csv'
SUP6 = {'[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+'}
MIST_EL = {'C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si'}
NOT_P1_LIBS = {'enveda-180', 'enveda-np-examples'}


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(f'[{time.monotonic() - T0:7.1f}s] {s}')
    print(LOG[-1], flush=True)


def sha256(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def struct_check(smi):
    """(one fragment, neutral, MIST elements) and heavy-atom count; None if unreadable."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None, -1
    ok = len(Chem.GetMolFrags(m)) == 1 and Chem.GetFormalCharge(m) == 0 and {a.GetSymbol() for a in m.GetAtoms()} <= MIST_EL
    return ok, m.GetNumHeavyAtoms()


# ------------------------------------------------------------------------------------------------------------ part A
def recount_p1(out):
    cen = json.load(open(CENSUS, encoding='utf-8'))
    out['inputs_unchanged_vs_census'] = {k: (sha256(v) == cen['input_sha256'].get(k)) for k, v in P.items()}
    log('inputs unchanged vs census:', all(out['inputs_unchanged_vs_census'].values()))
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'ionization_mode', 'adduct', 'precursor_error_ppm', 'num_peaks']
    df = pq.read_table(P['train'], columns=cols, use_threads=False, read_dictionary=cols[:5]).to_pandas()
    lib = df.ingest_lib.astype(str)
    p1lib = ~lib.isin(NOT_P1_LIBS)
    err = df.precursor_error_ppm.astype(float)
    elig = (df.ionization_mode.astype(str) == 'positive') & df.adduct.astype(str).isin(SUP6) & np.isfinite(err) & (err.abs() <= 10.0) & (df.num_peaks >= 5)
    log('train rows', len(df), '| eligible rows', int(elig.sum()), '| eligible rows in P1 libraries', int((elig & p1lib).sum()))
    ik = df.inchikey14.astype(str)
    n_el_p1 = ik[elig & p1lib].value_counts()                      # eligible spectra per identity, P1 libraries
    # SMILES variants per identity (all of them, with counts)
    sv = pd.DataFrame({'ik': ik, 's': df.normalized_smiles.astype(str)}).value_counts().reset_index(name='n')
    del df, lib, err, elig, ik
    rep = sv.sort_values(['ik', 'n', 's'], ascending=[True, False, True]).drop_duplicates('ik').set_index('ik').s   # tie -> lexicographic
    mk = pq.read_table(P['keys'], columns=['normalized_smiles', 'plain_key', 'metric_key']).to_pandas().drop_duplicates('normalized_smiles').set_index('normalized_smiles')
    sv['plain'] = sv.s.map(mk.plain_key)
    sv['metric'] = sv.s.map(mk.metric_key)
    keys_rep = {i: {i, mk.plain_key.get(s), mk.metric_key.get(s)} - {None} for i, s in rep.items()}
    keys_all = {}
    for i, a, b in zip(sv.ik, sv.plain, sv.metric):
        keys_all.setdefault(i, {i}).update(x for x in (a, b) if isinstance(x, str))
    out['identities'] = dict(train=len(rep), with_several_smiles=int((sv.groupby('ik').size() > 1).sum()))
    # exposure sets
    msg = set(json.load(open(P['msg_json'], encoding='utf-8'))['keys'])
    ref = pd.read_parquet(P['mist_ref'], columns=['inchikey', 'source'])
    msg |= set(ref.inchikey[ref.source == 'msg'])
    nplib1 = set(ref.inchikey[ref.source == 'canopus'])
    ft = pq.read_table(P['mist_slim'], columns=['ik14', 'fold', 'lib']).to_pandas()
    out['finetune_payload'] = dict(rows=len(ft), libraries=ft.lib.astype(str).value_counts().to_dict(),
                                   ik14_with_more_than_one_fold=int((ft.groupby('ik14').fold.nunique() > 1).sum()))
    seen_ik = set(ft.ik14[ft.fold.isin(['train', 'val'])])
    seen_keys = set()
    for i in seen_ik:
        seen_keys |= keys_all.get(i, {i})
    # natural-product flags from the public pool
    pool = pd.read_csv(P['pool'], usecols=['inchikey14', 'np_coconut', 'np_lotus', 'np_npatlas'], dtype={'inchikey14': str})
    fl = pool.groupby('inchikey14')[['np_coconut', 'np_lotus', 'np_npatlas']].max()
    npset = set(fl.index[(fl.np_coconut > 0) | (fl.np_lotus > 0)])
    npatlas = set(fl.index[fl.np_npatlas > 0])

    def flags(keyset_of):
        rows = []
        for i in rep.index:
            ks = keyset_of[i]
            rows.append((i, bool(ks & npset), bool(ks & msg), bool(ks & nplib1), bool(ks & seen_keys), bool(ks & npatlas)))
        return pd.DataFrame(rows, columns=['ik', 'np', 'msg', 'nplib1', 'ft_seen', 'npatlas']).set_index('ik')

    A = flags(keys_rep)
    A['n_el_p1'] = n_el_p1.reindex(A.index).fillna(0).astype(int)
    A['np_r10b_rule'] = [bool({mk.plain_key.get(s), mk.metric_key.get(s)} & npset) for s in rep.reindex(A.index)]
    cand = A.index[(A.np | A.np_r10b_rule) & ~A.msg & ~A.nplib1 & ~A.ft_seen & (A.n_el_p1 > 0)]
    # structure check on every SMILES variant of the candidates
    sv_c = sv[sv.ik.isin(set(cand))]
    chk = {s: struct_check(s) for s in sv_c.s.unique()}
    sv_c = sv_c.assign(core=[chk[s][0] for s in sv_c.s], heavy=[chk[s][1] for s in sv_c.s])
    sv_c['ok'] = sv_c.core.fillna(False).astype(bool) & sv_c.heavy.between(8, 30)
    ok_rep = pd.Series({i: bool(chk[rep[i]][0]) and 8 <= chk[rep[i]][1] <= 30 for i in cand}, dtype=bool)
    ok_all = sv_c.groupby('ik').ok.all()
    ok_any = sv_c.groupby('ik').ok.any()
    A['ok_rep'] = ok_rep.reindex(A.index).fillna(False).astype(bool)
    base = A.np & ~A.msg & ~A.nplib1 & ~A.ft_seen & (A.n_el_p1 > 0)
    p1 = base & A.ok_rep
    mine = set(A.index[p1])
    tab = pd.read_csv(P1KEYS, usecols=['inchikey14', 'estratos', 'n_esp_eleg_P1'])
    theirs = set(tab.inchikey14[tab.estratos.str.contains('P1')])
    out['P1'] = dict(identities=len(mine), eligible_spectra=int(A.n_el_p1[p1].sum()),
                     census_identities=cen['panels']['P1']['identities'], census_eligible_spectra=cen['panels']['P1']['eligible_spectra'],
                     only_mine=len(mine - theirs), only_census=len(theirs - mine),
                     spectra_per_identity_equal=bool((tab.set_index('inchikey14').n_esp_eleg_P1.reindex(sorted(mine & theirs)).values
                                                      == A.n_el_p1.reindex(sorted(mine & theirs)).values).all()))
    funnel = dict(np=int(A.np.sum()), np_not_msg=int((A.np & ~A.msg).sum()), np_not_msg_not_nplib1=int((A.np & ~A.msg & ~A.nplib1).sum()),
                  plus_not_seen_finetune=int((A.np & ~A.msg & ~A.nplib1 & ~A.ft_seen).sum()), plus_eligible_spectrum_P1_libs=int(base.sum()),
                  plus_structure_8_30=int(p1.sum()))
    out['funnel_identities'] = funnel
    out['sensitivity'] = dict(
        structure_all_smiles_variants_pass=int((base & ok_all.reindex(A.index).fillna(False).astype(bool)).sum()),
        structure_any_smiles_variant_passes=int((base & ok_any.reindex(A.index).fillna(False).astype(bool)).sum()),
        np_rule_r10b_only_metric_or_plain=int((A.np_r10b_rule & ~A.msg & ~A.nplib1 & ~A.ft_seen & (A.n_el_p1 > 0) & A.ok_rep).sum()),
    )
    B = flags(keys_all)
    exp_all = B.msg | B.nplib1 | B.ft_seen
    out['sensitivity']['exposure_with_keys_of_all_smiles_variants'] = int((p1 & ~exp_all.reindex(A.index)).sum())
    log('P1 recount', out['P1'])
    log('funnel', funnel)
    log('sensitivity', out['sensitivity'])


# ------------------------------------------------------------------------------------------------------------ part B
def d_ins(r, slot, v1_before=False):
    """MRR cost of inserting one wrong structure at rank `slot` in a list whose answer sits at 1-based rank r."""
    if r is None:
        return 0.0
    if v1_before:            # v1 already inserted at rank 2: answers at rank >= 2 sit one lower; rank 25 fell out
        if r == 1 or r >= 25:
            return 0.0
        r += 1
    if r < slot:
        return 0.0
    return 1.0 / 25 if r >= 25 else 1.0 / r - 1.0 / (r + 1)


def breakeven(ranks, rng, nboot=4000):
    ranks = list(ranks)
    n = len(ranks)
    ab = np.array([r is None for r in ranks])
    res = dict(n=n, absent=int(ab.sum()), p_absent=float(ab.mean()))
    for tag, slot, v1 in (('slot3_v1_not_inserted', 3, False), ('slot3_v1_inserted', 3, True), ('slot2_v1_alone', 2, False)):
        d = np.array([d_ins(r, slot, v1) for r in ranks])
        c = float(d.mean())
        pstar = slot * c / ab.mean() if ab.any() else float('inf')
        idx = rng.integers(0, n, (nboot, n))
        cb, abb = d[idx].mean(1), ab[idx].mean(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            bs = np.where(abb > 0, slot * cb / abb, np.inf)
        cpres = float(d[~ab].mean()) if (~ab).any() else 0.0
        res[tag] = dict(C=c, pi_star=pstar, ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                        cost_per_list_with_answer=cpres,
                        what_if_p_absent={f'{q:.2f}': slot * cpres * (1 - q) / q for q in (0.15, 0.25, 0.40, 0.60)})
    return res


def recheck_breakeven(out):
    rng = np.random.default_rng(7)
    lab = pd.DataFrame(json.load(open(P['r10b_labels'], encoding='utf-8'))).set_index('molecule_id')
    L = pd.read_parquet(P['r10b_lists'], columns=['molecule_id', 'pos', 'smiles', 'ik14', 'is_true']).sort_values(['molecule_id', 'pos'])
    F = pd.read_parquet(P['r10b_forms'], columns=['molecule_id', 'tp']).set_index('molecule_id').tp
    lm = pd.read_parquet(P['r10b_evidence'], columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max()
    pre = pd.read_csv(P['r10b_pre'], dtype=str, keep_default_na=False).set_index('molecule_id').iloc[:, 0]
    te = pd.read_parquet(P['r10b_test'], columns=['molecule_id', 'adduct'])
    allpos = te.adduct.astype(str).str.strip().str.endswith('+').groupby(te.molecule_id).all()
    rk_tp, rk_true, rk_key, weak = {}, {}, {}, {}
    for m, g in L.groupby('molecule_id'):
        sm = g.smiles.tolist()
        t = int(F[m])
        rk_tp[m] = None if t < 0 else t + 1
        it = np.flatnonzero(g.is_true.to_numpy(bool))
        rk_true[m] = int(it[0]) + 1 if len(it) else None
        tk = {lab.loc[m, 'key'], lab.loc[m, 'plain_key']}
        ik = [j for j, k in enumerate(g.ik14) if k in tk]
        rk_key[m] = ik[0] + 1 if ik else None
        leader_pre = pre[m].split(';')[0] if m in pre.index else sm[0]
        weak[m] = (not lm.get(m, 0.0) >= 0.825) and leader_pre == sm[0] and bool(allpos.get(m, False))
    mols = sorted(rk_tp)
    out['rank_agreement'] = dict(lists=len(mols), tp_vs_is_true=sum(rk_tp[m] == rk_true[m] for m in mols),
                                 tp_vs_label_keys=sum(rk_tp[m] == rk_key[m] for m in mols))
    wk = [m for m in mols if weak[m]]
    isnp = lab.is_np.astype(bool)
    out['weak_group'] = dict(n=len(wk), leader=sum(rk_tp[m] == 1 for m in wk), tail=sum(rk_tp[m] is not None and rk_tp[m] >= 2 for m in wk),
                             missing=sum(rk_tp[m] is None for m in wk), np=sum(bool(isnp[m]) for m in wk))
    log('rank agreement', out['rank_agreement'], '| weak group', out['weak_group'])
    out['breakeven'] = dict(B1_weak_all=breakeven([rk_tp[m] for m in wk], rng), B2_weak_np=breakeven([rk_tp[m] for m in wk if isnp[m]], rng),
                            weak_not_np=breakeven([rk_tp[m] for m in wk if not isnp[m]], rng))
    for k, v in out['breakeven'].items():
        log(f"break-even {k}: n {v['n']} absent {v['absent']} ({v['p_absent']:.3f}) | slot3 no-v1 {v['slot3_v1_not_inserted']['pi_star']:.4f} "
            f"{[round(x, 3) for x in v['slot3_v1_not_inserted']['ci95']]} | slot3 v1 {v['slot3_v1_inserted']['pi_star']:.4f} "
            f"{[round(x, 3) for x in v['slot3_v1_inserted']['ci95']]} | slot2 v1 alone {v['slot2_v1_alone']['pi_star']:.4f} {[round(x, 3) for x in v['slot2_v1_alone']['ci95']]}")


# ------------------------------------------------------------------------------------------------------------ part C
def kmin(n, p0):
    """Least k whose two-sided 95% Clopper-Pearson lower bound exceeds p0 (n + 1 if none)."""
    if p0 >= 1:
        return n + 1
    lo, hi = 0, n + 1
    while lo < hi:                                     # the lower bound grows with k
        k = (lo + hi) // 2
        if k >= 1 and stats.beta.ppf(0.025, k, n - k + 1) > p0:
            hi = k
        else:
            lo = k + 1
    return lo


def power(n, p0, p1):
    k = kmin(n, p0)
    return 0.0 if k > n else float(stats.binom.sf(k - 1, n, p1))


def recheck_power(out):
    pw = json.load(open(POWER, encoding='utf-8'))
    be = out['breakeven']
    b1v1, b1n = be['B1_weak_all']['slot3_v1_inserted']['pi_star'], be['B1_weak_all']['slot3_v1_not_inserted']['pi_star']
    z = stats.norm.ppf
    approx = lambda p0, p1: ((z(0.975) * np.sqrt(p0 * (1 - p0)) + z(0.80) * np.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2  # noqa: E731
    checks = {
        'B1_v1_pi1_0.25': dict(pi_star=b1v1, census_n80=pw['power']['scenarios']['B1_weak_all']['grid']['pi1=0.25']['n80_insertions'],
                               normal_approx_n=approx(b1v1, 0.25), power_at=dict((str(n), power(n, b1v1, 0.25)) for n in (10000, 19800, 25000))),
        'B1_v1_pi1_0.30': dict(census_n80=pw['power']['scenarios']['B1_weak_all']['grid']['pi1=0.30']['n80_insertions'],
                               normal_approx_n=approx(b1v1, 0.30), power_at=dict((str(n), power(n, b1v1, 0.30)) for n in (303, 474))),
        'B1_nov1_pi1_0.25': dict(pi_star=b1n, census_n80=pw['power']['scenarios']['B1_weak_all_v1_not_inserted']['grid']['pi1=0.25']['n80_insertions'],
                                 normal_approx_n=approx(b1n, 0.25), power_at=dict((str(n), power(n, b1n, 0.25)) for n in (90, 97, 303))),
    }
    out['power_checks'] = checks
    log('power checks', json.dumps(checks))
    # what the available P1 gives (insertions = identities x pass rate), and the width of a precision estimate
    n_p1 = out['P1']['identities']
    p2 = be['B1_weak_all']['slot2_v1_alone']['pi_star']
    avail = {}
    for name, p0 in (('slot3_B1_v1', b1v1), ('slot3_B1_no_v1', b1n), ('slot2_v1_alone_B1', p2)):
        avail[name] = dict(pi_star=p0, by_c={})
        for c in (0.05, 0.10, 0.15, 0.20):
            n = int(round(n_p1 * c))
            avail[name]['by_c'][f'{c:.2f}'] = dict(insertions=n, power={f'{p1:.2f}': round(power(n, p0, p1), 3) for p1 in (0.25, 0.30, 0.35, 0.50)})
    out['power_available_P1'] = avail
    widths = {}
    for n in (150, 300, 450, 600):
        k = int(round(0.3 * n))
        widths[str(n)] = [round(float(stats.beta.ppf(0.025, k, n - k + 1)), 3), round(float(stats.beta.ppf(0.975, k + 1, n - k)), 3)]
    out['cp_interval_at_precision_0.30'] = widths
    log('power with available P1', json.dumps(avail))
    log('CP 95% interval for an observed precision of 0.30', widths)


def main():
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    RUN.mkdir(parents=True, exist_ok=True)
    out = dict(script='verify_census.py', run=STAMP, verifies='census.py run 20261126T020526Z')
    recount_p1(out)
    recheck_breakeven(out)
    recheck_power(out)
    out['elapsed_seconds'] = round(time.monotonic() - T0, 1)
    (RUN / 'verify.json').write_text(json.dumps(out, indent=1, default=str), encoding='utf-8')
    log('written', RUN / 'verify.json')


if __name__ == '__main__':
    code = 0
    try:
        main()
    except Exception:
        code = 1
        log(traceback.format_exc())
    finally:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / 'execution.log').write_text('\n'.join(LOG) + '\n', encoding='utf-8')
        (RUN / 'run.json').write_text(json.dumps(dict(script='verify_census.py', script_sha256=sha256(Path(__file__)), started_utc=STAMP,
                                                      seconds=round(time.monotonic() - T0, 1), exit_code=code, threads=1, gpu=False,
                                                      python=sys.version), indent=1), encoding='utf-8')
    sys.exit(code)
