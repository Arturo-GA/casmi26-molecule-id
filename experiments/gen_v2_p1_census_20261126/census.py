"""E3 / GEN v2 - census of panel P1 for the second-slot gate (CPU, one thread, read-only). Protocol: PROTOCOL.txt.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\gen_v2_p1_census_20261126\\census.py

Writes results/census.json, results/power.json, results/p1_keys.csv, results/p1_candidates.parquet and
runs/<UTC>_census/{run.json,execution.log}. Loads no model weights, uses no network, no GPU, no Kaggle.
Does not use tools/run_experiment.py (it appends to experiments/runs_ledger.jsonl, an existing file).
"""
import os

for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import scipy  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger, rdBase  # noqa: E402
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402
from scipy import stats  # noqa: E402

RDLogger.DisableLog('rdApp.*')
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / 'results'
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RUN = HERE / 'runs' / f'{STAMP}_census'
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
    lotus=ROOT / 'research' / 'external' / 'np_knowledge_table' / 'lotus_structure_genus.parquet',
    len_smiles=ROOT / 'experiments' / 'frigid_bench_20261123' / 'payload' / 'len_train_smiles.txt',
    r10b_labels=ROOT / 'experiments' / 'r10b_external_np_0501' / 'panel' / 'labels' / 'all_labels.json',
    r10b_evidence=R10B_OUT / 'final_candidate_evidence.parquet',
    r10b_pre=R10B_OUT / 'submission_pre_apex_extlib.csv',
    r10b_lists=ROOT / 'experiments' / 'gen_insert_20261123' / 'private' / 'lists_R.parquet',
    r10b_forms=ROOT / 'experiments' / 'gen_insert_20261123' / 'private' / 'formulas_R.parquet',
    r10b_test=ROOT / 'experiments' / 'mist_ft_20261123' / 'payload' / 'R_test.parquet',
    r10b_weak_published=ROOT / 'experiments' / 'gen_insert_20261123' / 'results' / 'weak_group_r10b.json',
)

ENVEDA180, NPX = 'enveda-180', 'enveda-np-examples'
SUP6 = ('[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+')   # positive, in the ten of the test, MIST
MIST_EL = {'C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si'}
HEAVY_MIN, HEAVY_MAX = 8, 30
PPM_MAX, PEAKS_MIN = 10.0, 5
WIN_PPM = 10.0
PI1_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.50)
C_GRID = (0.05, 0.10, 0.15, 0.20)
PRIMARY = dict(scenario='B2', pi1=0.25, c=0.10)
NMAX = 20000
SEED = 20261126


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(f'[{time.monotonic() - T0:7.1f}s] {s}')
    print(LOG[-1], flush=True)


def sha256(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def H(s):
    """The hash of experiments/mist_ft_20261123/prep_local.py (scaffold folds)."""
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def cat_flag(s, fn):
    """Boolean per row of a pandas categorical, evaluating fn once per category (code -1 -> False)."""
    v = np.array([bool(fn(c)) for c in s.cat.categories] + [False])
    return v[s.cat.codes.to_numpy()]


def cat_map(s, fn, default):
    v = np.array([fn(c) for c in s.cat.categories] + [default])
    return v[s.cat.codes.to_numpy()]


_FRX = re.compile(r'([A-Z][a-z]?)(\d*)')
_FCACHE = {}


def canon_formula(f):
    if not isinstance(f, str) or not f:
        return None
    r = _FCACHE.get(f)
    if r is None:
        c = collections.Counter()
        for el, n in _FRX.findall(f):
            c[el] += int(n) if n else 1
        r = _FCACHE[f] = tuple(sorted(c.items()))
    return r


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    p = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(n=int(len(x)), mean=round(float(x.mean()), 3), p5=float(p[0]), p25=float(p[1]), median=float(p[2]), p75=float(p[3]), p95=float(p[4]),
                max=float(x.max()))


def counts(series, top=None):
    vc = pd.Series(series).value_counts()
    if top:
        vc = vc.head(top)
    return {str(k): int(v) for k, v in vc.items()}


# --------------------------------------------------------------------------------------------- break-even (slot 3)
def d3(r, v1_inserted):
    """Cost of one insertion at rank 3 for a list whose answer sits at 1-based rank r (None = absent)."""
    if r is None:
        return 0.0
    if v1_inserted:                              # v1 already put a structure at rank 2: the answer is one lower
        if r == 1 or r >= 25:
            return 0.0
        r = r + 1
    if r <= 2:
        return 0.0
    if r >= 25:
        return 1.0 / 25
    return 1.0 / r - 1.0 / (r + 1)


def breakeven(ranks, rng, nboot=4000):
    ranks = list(ranks)
    n = len(ranks)
    out = dict(n=n)
    absent = np.array([r is None for r in ranks])
    out['rank_distribution'] = dict(r1=sum(r == 1 for r in ranks), r2=sum(r == 2 for r in ranks), r3=sum(r == 3 for r in ranks),
                                    r4_5=sum(r is not None and 4 <= r <= 5 for r in ranks), r6_10=sum(r is not None and 6 <= r <= 10 for r in ranks),
                                    r11_25=sum(r is not None and 11 <= r <= 25 for r in ranks), absent=int(absent.sum()))
    out['p_absent'] = float(absent.mean()) if n else float('nan')
    for tag, v1 in (('v1_not_inserted', False), ('v1_inserted', True)):
        d = np.array([d3(r, v1) for r in ranks])
        c3 = float(d.mean()) if n else float('nan')
        pstar = 3 * c3 / out['p_absent'] if n and out['p_absent'] > 0 else float('nan')
        glob = c3 / (1 / 3 + c3) if n else float('nan')
        bs = []
        if n:
            idx = rng.integers(0, n, (nboot, n))
            cb, ab = d[idx].mean(1), absent[idx].mean(1)
            with np.errstate(divide='ignore', invalid='ignore'):
                bs = np.where(ab > 0, 3 * cb / ab, np.nan)
        out[tag] = dict(C3=c3, pi_star=pstar, pi_star_ci95=[float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))] if n else None,
                        pi_star_global_ARCHITECTURES=glob)
    out['pi_star_conservative'] = max(out['v1_not_inserted']['pi_star'], out['v1_inserted']['pi_star'])
    return out


def r10b_breakeven(rng):
    lab = pd.DataFrame(json.load(open(P['r10b_labels'], encoding='utf-8'))).set_index('molecule_id')
    L = pd.read_parquet(P['r10b_lists'], columns=['molecule_id', 'pos', 'smiles']).sort_values(['molecule_id', 'pos'])
    lists = {m: g.smiles.tolist() for m, g in L.groupby('molecule_id')}
    forms = pd.read_parquet(P['r10b_forms'], columns=['molecule_id', 'tp']).set_index('molecule_id')
    ev = pd.read_parquet(P['r10b_evidence'], columns=['molecule_id', 'library_max'])
    lm = ev.groupby('molecule_id').library_max.max().to_dict()
    pre = dict(pd.read_csv(P['r10b_pre'], dtype=str, keep_default_na=False).values)
    test = pd.read_parquet(P['r10b_test'], columns=['molecule_id', 'adduct'])
    po = test.assign(p=test.adduct.astype(str).str.strip().str.endswith('+')).groupby('molecule_id').p.all().to_dict()
    mols = sorted(lists)
    weak = {m: (not lm.get(m, 0.0) >= 0.825) and pre.get(m, ';'.join(lists[m])).split(';')[0] == lists[m][0] and bool(po.get(m, False)) for m in mols}
    rank = {m: (None if forms.loc[m, 'tp'] < 0 else int(forms.loc[m, 'tp']) + 1) for m in mols}
    is_np = {m: bool(lab.loc[m, 'is_np']) for m in mols}
    wk = [m for m in mols if weak[m]]
    pub = json.load(open(P['r10b_weak_published'], encoding='utf-8'))['weak group']
    mine = dict(n=len(wk), leader=sum(rank[m] == 1 for m in wk), tail=sum(rank[m] is not None and rank[m] >= 2 for m in wk), missing=sum(rank[m] is None for m in wk))
    check = all(mine[k] == pub[k] for k in ('n', 'leader', 'tail', 'missing'))
    log('R10b weak group replicated:', mine, '| published', {k: pub[k] for k in ('n', 'leader', 'tail', 'missing')}, '| identical' if check else '| MISMATCH')
    out = dict(replication=dict(mine=mine, published={k: pub[k] for k in ('n', 'leader', 'tail', 'missing')}, identical=check))
    out['B1_weak_all'] = breakeven([rank[m] for m in wk], rng)
    out['B2_weak_np'] = breakeven([rank[m] for m in wk if is_np[m]], rng)
    out['ref_all_lists'] = breakeven([rank[m] for m in mols], rng)
    out['ref_all_np_lists'] = breakeven([rank[m] for m in mols if is_np[m]], rng)
    out['B3_test_claim'] = dict(note='answer at rank 1 or absent in the weak group (author of the 0.509 base, leaderboard probes; not verifiable here)',
                                C3=0.0, pi_star=0.0, pi_star_conservative=0.0)
    return out


# --------------------------------------------------------------------------------------------- power (Clopper-Pearson)
def cp_lower(k, n):
    return 0.0 if k <= 0 else float(stats.beta.ppf(0.025, k, n - k + 1))


def kmin_sequence(pstar, nmax=NMAX):
    """kmin[n] = least k with the two-sided 95% Clopper-Pearson lower bound > pstar (n+1 when impossible)."""
    km = np.zeros(nmax + 1, dtype=np.int64)
    km[0] = 1
    k = 0
    for n in range(1, nmax + 1):
        k = max(k, 0)
        while k <= n and cp_lower(k, n) <= pstar:
            k += 1
        km[n] = k
        # the next n never needs fewer successes; keep k as the starting point
    return km


def n80(km, pi1, nmax=NMAX, run=10, target=0.80):
    n = np.arange(nmax + 1)
    pw = np.where(km <= n, stats.binom.sf(km - 1, n, pi1), 0.0)
    pw[0] = 0.0
    ok = pw >= target
    # first n with power >= target at n and at the next `run` sizes
    win = np.convolve(ok.astype(int), np.ones(run + 1, dtype=int), mode='full')[run:run + nmax + 1]
    hit = np.flatnonzero(win == run + 1)
    return (int(hit[0]) if len(hit) else None), pw


def run_power(be, n_avail):
    b2 = be['B2_weak_np']
    b2v = max(('v1_not_inserted', 'v1_inserted'), key=lambda v: b2[v]['pi_star'])
    scen = {
        'B1_weak_all': be['B1_weak_all']['pi_star_conservative'],
        'B1_weak_all_v1_not_inserted': be['B1_weak_all']['v1_not_inserted']['pi_star'],
        'B2_weak_np': b2['pi_star_conservative'],
        'B2_weak_np_v1_not_inserted': b2['v1_not_inserted']['pi_star'],
        'B2_weak_np_ci_upper': b2[b2v]['pi_star_ci95'][1] if b2[b2v]['pi_star_ci95'] else None,
        'B3_test_claim': 0.0,
    }
    out = dict(method='two-sided 95% Clopper-Pearson; power = P(lower bound > pi*); n80 = first n with power >= 0.80 at n and the next 10 sizes',
               nmax=NMAX, scenarios={})
    for name, pstar in scen.items():
        if pstar is None or not np.isfinite(pstar):
            continue
        t = time.monotonic()
        km = kmin_sequence(pstar)
        rows = {}
        for pi1 in PI1_GRID:
            nn, pw = n80(km, pi1)
            ids = {f'c={c:.2f}': (int(np.ceil(nn / c)) if nn is not None else None) for c in C_GRID}
            avail = {}
            for panel, N in n_avail.items():
                avail[panel] = {f'c={c:.2f}': dict(n_insertions=int(round(N * c)), power=round(float(pw[min(int(round(N * c)), NMAX)]), 3)) for c in C_GRID}
            rows[f'pi1={pi1:.2f}'] = dict(n80_insertions=nn, identities_needed=ids, power_with_available=avail,
                                           kmin_at_n80=(int(km[nn]) if nn is not None else None))
        out['scenarios'][name] = dict(pi_star=float(pstar), grid=rows)
        log(f'power {name}: pi*={pstar:.4f} ({time.monotonic() - t:.1f}s)', '| n80 at pi1 0.25:', rows['pi1=0.25']['n80_insertions'])
    sc = out['scenarios'].get(PRIMARY['scenario'])
    if sc:
        g = sc['grid'][f"pi1={PRIMARY['pi1']:.2f}"]
        out['primary'] = dict(PRIMARY, pi_star=sc['pi_star'], n80_insertions=g['n80_insertions'],
                              identities_needed=g['identities_needed'][f"c={PRIMARY['c']:.2f}"], power_with_available={k: v[f"c={PRIMARY['c']:.2f}"] for k, v in g['power_with_available'].items()})
    return out


# --------------------------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    RES.mkdir(exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    hashes = {k: sha256(v) for k, v in P.items()}
    log('inputs hashed', len(hashes))

    # 1. train metadata (no peaks)
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'ionization_mode', 'instrument_type', 'adduct', 'precursor_error_ppm', 'num_peaks']
    t = pq.read_table(P['train'], columns=cols, use_threads=False,
                      read_dictionary=['ingest_lib', 'inchikey14', 'normalized_smiles', 'ionization_mode', 'instrument_type', 'adduct'])
    df = t.to_pandas()
    del t
    log('train rows', len(df))
    ikc = df.inchikey14.cat.codes.to_numpy().astype(np.int64)
    IK = np.asarray(df.inchikey14.cat.categories, dtype=object)
    K = len(IK)
    assert (ikc >= 0).all()
    pos = cat_flag(df.ionization_mode, lambda s: str(s).lower().startswith('pos'))
    neg = cat_flag(df.ionization_mode, lambda s: str(s).lower().startswith('neg'))
    sup = cat_flag(df.adduct, lambda a: str(a) in SUP6)
    err = df.precursor_error_ppm.to_numpy(float)
    npk = df.num_peaks.to_numpy()
    qual = np.isfinite(err) & (np.abs(err) <= PPM_MAX) & (npk >= PEAKS_MIN)
    elig = pos & sup & qual
    possup = pos & sup
    grp = cat_map(df.ingest_lib, lambda l: 1 if l == ENVEDA180 else 2 if l == NPX else 0, -1)   # 0 = P1 libraries
    libs = list(df.ingest_lib.cat.categories)
    libc = df.ingest_lib.cat.codes.to_numpy()

    def bc(mask):
        return np.bincount(ikc[mask], minlength=K)

    n_rows = {g: bc(grp == g) for g in (0, 1, 2)}
    n_pos = {g: bc((grp == g) & pos) for g in (0, 1, 2)}
    n_neg = {g: bc((grp == g) & neg) for g in (0, 1, 2)}
    n_el = {g: bc((grp == g) & elig) for g in (0, 1, 2)}
    n_ps = {g: bc((grp == g) & possup) for g in (0, 1, 2)}
    lib_present = {l: bc(libc == i) > 0 for i, l in enumerate(libs)}
    lib_elig = {l: bc((libc == i) & elig) > 0 for i, l in enumerate(libs)}

    census = dict(protocol='PROTOCOL.txt (2026-11-26 02:00 UTC)', run=STAMP, thresholds=dict(adducts=list(SUP6), ppm_max=PPM_MAX, peaks_min=PEAKS_MIN,
                  heavy=[HEAVY_MIN, HEAVY_MAX], window_ppm=WIN_PPM, mist_elements=sorted(MIST_EL)))
    lib_stats = {}
    for i, l in enumerate(libs):
        m = libc == i
        lib_stats[l] = dict(rows=int(m.sum()), identities=int(lib_present[l].sum()), positive_rows=int((m & pos).sum()), negative_rows=int((m & neg).sum()),
                            rows_supported_positive_adduct=int((m & possup).sum()), rows_eligible=int((m & elig).sum()),
                            rows_precursor_error_nan=int((m & ~np.isfinite(err)).sum()), identities_with_eligible=int(lib_elig[l].sum()),
                            instruments=counts(df.instrument_type[m].astype(str), 6), adducts_top=counts(df.adduct[m].astype(str), 8))
    census['libraries'] = lib_stats
    log('libraries', {l: (v['rows'], v['identities']) for l, v in lib_stats.items()})

    # 2. representative SMILES and keys per identity
    smc = df.normalized_smiles.cat.codes.to_numpy().astype(np.int64)
    SM = np.asarray(df.normalized_smiles.cat.categories, dtype=object)
    vc = pd.DataFrame({'i': ikc, 's': smc}).value_counts().reset_index(name='n')
    n_smiles_per_ik = vc.groupby('i').size()
    rep = vc.sort_values(['i', 'n', 's'], ascending=[True, False, True]).drop_duplicates('i').set_index('i').s
    smiles = SM[rep.reindex(np.arange(K)).to_numpy().astype(np.int64)]
    mk = pq.read_table(P['keys'], columns=['normalized_smiles', 'plain_key', 'metric_key'], use_threads=False).to_pandas().set_index('normalized_smiles')
    mk = mk[~mk.index.duplicated()]
    plain = mk.plain_key.reindex(smiles).to_numpy(dtype=object)
    metric = mk.metric_key.reindex(smiles).to_numpy(dtype=object)
    census['identities'] = dict(train_identities=K, with_several_smiles=int((n_smiles_per_ik > 1).sum()),
                                missing_metric_key=int(pd.isna(metric).sum()))
    del df, vc
    log('identities', K, '| several SMILES', census['identities']['with_several_smiles'])

    # 3. exposure sets
    msg_a = set(json.load(open(P['msg_json'], encoding='utf-8'))['keys'])
    ref = pd.read_parquet(P['mist_ref'], columns=['inchikey', 'split', 'source', 'smiles'])
    msg_b = set(ref.inchikey[ref.source == 'msg'])
    can = set(ref.inchikey[ref.source == 'canopus'])
    msg = msg_a | msg_b
    ft = pq.read_table(P['mist_slim'], columns=['ik14', 'fold', 'lib', 'smiles'], use_threads=False).to_pandas().drop_duplicates('ik14')
    ft_seen_ik = set(ft.ik14[ft.fold.isin(['train', 'val'])])
    ft_test_ik = set(ft.ik14[ft.fold == 'test'])
    pos_of = {k: i for i, k in enumerate(IK)}
    ft_seen_keys = set(ft_seen_ik)
    for k in ft_seen_ik:
        i = pos_of.get(k)
        if i is not None:
            for x in (plain[i], metric[i]):
                if isinstance(x, str):
                    ft_seen_keys.add(x)

    def any_in(S):
        return np.fromiter(((IK[i] in S) or (plain[i] in S) or (metric[i] in S) for i in range(K)), bool, K)

    in_msg_a, in_msg_b, in_can, ft_seen = any_in(msg_a), any_in(msg_b), any_in(can), any_in(ft_seen_keys)
    in_msg = in_msg_a | in_msg_b
    in_ft_test = np.fromiter((IK[i] in ft_test_ik for i in range(K)), bool, K)
    census['exposure'] = dict(msg_keys_json=len(msg_a), msg_keys_mist_labels=len(msg_b), msg_union=len(msg), nplib1_keys=len(can),
                              finetune_seen_identities=len(ft_seen_ik), finetune_test_identities=len(ft_test_ik),
                              train_identities_in_msg_json=int(in_msg_a.sum()), train_identities_in_msg_mist_labels=int(in_msg_b.sum()),
                              train_identities_in_msg_union=int(in_msg.sum()), train_identities_in_nplib1=int(in_can.sum()),
                              train_identities_seen_by_finetune=int(ft_seen.sum()))
    npx_ids = lib_present[NPX]
    census['exposure']['np_examples_in_msg'] = f'{int((npx_ids & in_msg).sum())} of {int(npx_ids.sum())}'
    log('exposure', census['exposure'])

    # 4. natural-product flags (rule of experiments/r10b_external_np_0501/census.py: COCONUT or LOTUS)
    pool = pd.read_csv(P['pool'], usecols=['inchikey14', 'formula', 'monoisotopic_mass', 'log1p_substances', 'log1p_pubmed', 'np_coconut', 'np_lotus', 'np_npatlas'],
                       dtype={'inchikey14': str, 'formula': str}, engine='c')
    fl = pool.groupby('inchikey14')[['np_coconut', 'np_lotus', 'np_npatlas']].max()
    fdict = {k: (int(a), int(b), int(c)) for k, a, b, c in zip(fl.index, fl.np_coconut, fl.np_lotus, fl.np_npatlas)}
    coc = np.zeros(K, bool)
    lot = np.zeros(K, bool)
    npa = np.zeros(K, bool)
    known = np.zeros(K, bool)
    for i in range(K):
        for x in (IK[i], metric[i], plain[i]):
            v = fdict.get(x) if isinstance(x, str) else None
            if v is not None:
                known[i] = True
                coc[i] |= bool(v[0])
                lot[i] |= bool(v[1])
                npa[i] |= bool(v[2])
    is_np = coc | lot
    lg = pd.read_parquet(P['lotus'], columns=['ik14', 'kingdom'])
    kv = lg.value_counts(['ik14', 'kingdom']).reset_index(name='n').sort_values(['ik14', 'n', 'kingdom'], ascending=[True, False, True]).drop_duplicates('ik14')
    kingdom = dict(zip(kv.ik14, kv.kingdom))
    kd = np.array([kingdom.get(metric[i]) or kingdom.get(plain[i]) or kingdom.get(IK[i]) or '' for i in range(K)], dtype=object)
    census['natural_products'] = dict(rule='np_coconut or np_lotus in pool_popularity.csv (experiments/r10b_external_np_0501/census.py, annotate)',
                                      train_identities_in_pool=int(known.sum()), np=int(is_np.sum()), np_coconut=int(coc.sum()), np_lotus=int(lot.sum()),
                                      np_npatlas=int(npa.sum()), npatlas_only=int((npa & ~is_np).sum()),
                                      by_library={l: dict(identities=int(lib_present[l].sum()), np=int((lib_present[l] & is_np).sum()),
                                                          np_lotus=int((lib_present[l] & lot).sum())) for l in libs})
    log('NP', {k: v for k, v in census['natural_products'].items() if k != 'by_library'})

    # 5. which identities need structure properties (core filters, plus the extensions of the criterion)
    expo_ok = ~in_msg & ~in_can & ~ft_seen
    any_el = (n_el[0] + n_el[1] + n_el[2]) > 0
    any_ps = (n_ps[0] + n_ps[1] + n_ps[2]) > 0
    need = ((is_np | npa) & ~in_msg & ~ft_seen & any_ps)
    idx_need = np.flatnonzero(need)
    log('structures to read', len(idx_need))
    heavy = np.full(K, -1, np.int64)
    struct_core = np.zeros(K, bool)          # one fragment, neutral, MIST elements
    mass = np.full(K, np.nan)
    formula = np.empty(K, dtype=object)
    scaf = np.empty(K, dtype=object)
    fps = {}
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    reasons = collections.Counter()
    for i in idx_need:
        m = Chem.MolFromSmiles(smiles[i]) if isinstance(smiles[i], str) else None
        if m is None:
            reasons['unreadable'] += 1
            continue
        heavy[i] = m.GetNumHeavyAtoms()
        nfrag = len(Chem.GetMolFrags(m))
        chg = Chem.GetFormalCharge(m)
        els = {a.GetSymbol() for a in m.GetAtoms()}
        ok = True
        if nfrag != 1:
            reasons['several_fragments'] += 1
            ok = False
        if chg != 0:
            reasons['charged'] += 1
            ok = False
        if not els <= MIST_EL:
            reasons['element_outside_mist'] += 1
            ok = False
        struct_core[i] = ok
        mass[i] = Descriptors.ExactMolWt(m)
        formula[i] = rdMolDescriptors.CalcMolFormula(m)
        scaf[i] = MurckoScaffold.MurckoScaffoldSmiles(mol=m) or IK[i]
        fps[i] = fpg.GetFingerprint(m)
    in_range = (heavy >= HEAVY_MIN) & (heavy <= HEAVY_MAX)
    struct_ok = struct_core & in_range
    census['structure_rejections_among_read'] = dict(reasons)
    log('structures read', dict(reasons))

    # 6. panels
    P1 = is_np & expo_ok & (n_el[0] > 0) & struct_ok
    T = is_np & expo_ok & (n_el[1] > 0) & struct_ok
    X = is_np & expo_ok & (n_el[2] > 0) & struct_ok
    ext = dict(
        P1_heavy_31_plus=int((is_np & expo_ok & (n_el[0] > 0) & struct_core & (heavy > HEAVY_MAX)).sum()),
        P1_heavy_below_8=int((is_np & expo_ok & (n_el[0] > 0) & struct_core & (heavy >= 0) & (heavy < HEAVY_MIN)).sum()),
        P1_npatlas_only_extra=int((npa & ~is_np & expo_ok & (n_el[0] > 0) & struct_ok).sum()),
        P1_without_quality_filter_extra=int((is_np & expo_ok & (n_el[0] == 0) & (n_ps[0] > 0) & struct_ok).sum()),
        P1_with_nplib1_inside_extra=int((is_np & ~in_msg & in_can & ~ft_seen & (n_el[0] > 0) & struct_ok).sum()),
        T_heavy_31_plus=int((is_np & expo_ok & (n_el[1] > 0) & struct_core & (heavy > HEAVY_MAX)).sum()),
        P1_or_T_or_X_unique=int((P1 | T | X).sum()),
        P1_and_T_overlap=int((P1 & T).sum()), P1_and_X_overlap=int((P1 & X).sum()),
    )
    # funnel per library and for the union of P1 libraries
    funnel = {}
    for l in libs:
        g = 0 if l not in (ENVEDA180, NPX) else (1 if l == ENVEDA180 else 2)
        s0 = lib_present[l]
        s1 = s0 & is_np
        s2 = s1 & ~in_msg
        s3 = s2 & ~in_can
        s4 = s3 & ~ft_seen
        s5 = s4 & lib_elig[l]
        s6 = s5 & struct_core
        s7 = s6 & in_range
        funnel[l] = dict(identities=int(s0.sum()), np=int(s1.sum()), not_massspecgym=int(s2.sum()), not_nplib1=int(s3.sum()), not_seen_by_finetune=int(s4.sum()),
                         eligible_spectrum_in_this_library=int(s5.sum()), structure_core=int(s6.sum()), heavy_8_30=int(s7.sum()),
                         heavy_31_plus=int((s6 & (heavy > HEAVY_MAX)).sum()), np_lotus_in_final=int((s7 & lot).sum()))
    u0 = np.zeros(K, bool)
    for l in libs:
        if l not in (ENVEDA180, NPX):
            u0 |= lib_present[l]
    funnel['UNION_P1_LIBRARIES'] = dict(identities=int(u0.sum()), np=int((u0 & is_np).sum()), not_massspecgym=int((u0 & is_np & ~in_msg).sum()),
                                        not_nplib1=int((u0 & is_np & ~in_msg & ~in_can).sum()), not_seen_by_finetune=int((u0 & is_np & expo_ok).sum()),
                                        eligible_spectrum=int((u0 & is_np & expo_ok & (n_el[0] > 0)).sum()),
                                        structure_core=int((is_np & expo_ok & (n_el[0] > 0) & struct_core).sum()), heavy_8_30=int(P1.sum()))
    census['funnel'] = funnel
    census['extensions'] = ext
    log('P1', int(P1.sum()), '| T', int(T.sum()), '| X', int(X.sum()), '| ext', ext)

    # 7. novelty marks for panel identities
    panel_idx = np.flatnonzero(P1 | T | X)
    msg_train = ref[(ref.source == 'msg') & (ref.split == 'train')].drop_duplicates('inchikey')
    msg_fps = []
    for s in msg_train.smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            msg_fps.append(fpg.GetFingerprint(m))
    nn_msg = np.full(K, np.nan)
    for i in panel_idx:
        nn_msg[i] = max(DataStructs.BulkTanimotoSimilarity(fps[i], msg_fps))
    log('nearest MassSpecGym-train neighbour done', len(msg_fps), 'references')
    ftr = ft[ft.fold.isin(['train', 'val'])]
    ft_scaf, ft_fps = set(), []
    for k, s in zip(ftr.ik14, ftr.smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        ft_scaf.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m) or k)
        ft_fps.append(fpg.GetFingerprint(m))
    scaf_seen = np.zeros(K, bool)
    for i in panel_idx:
        scaf_seen[i] = scaf[i] in ft_scaf
    log('fine-tune scaffolds', len(ft_scaf), '| fingerprints', len(ft_fps))
    nn_ft = np.full(K, np.nan)
    t1 = time.monotonic()
    probe = panel_idx[:200]
    for i in probe:
        nn_ft[i] = max(DataStructs.BulkTanimotoSimilarity(fps[i], ft_fps))
    per = (time.monotonic() - t1) / max(len(probe), 1)
    est = per * len(panel_idx)
    order_hash = {i: H('P1-20261126:' + IK[i]) for i in panel_idx}
    rank_of = {i: r for r, i in enumerate(sorted(panel_idx, key=lambda i: order_hash[i]), 1)}
    if est <= 360:
        todo = panel_idx[200:]
        nn_ft_scope = 'all panel identities'
    else:
        probe_set = set(probe.tolist())
        todo = [i for i in sorted(panel_idx, key=lambda i: order_hash[i])[:5000] if i not in probe_set]
        nn_ft_scope = f'subsample: first 5000 by the order hash plus 200 probes (estimated full time {est:.0f} s)'
    for i in todo:
        nn_ft[i] = max(DataStructs.BulkTanimotoSimilarity(fps[i], ft_fps))
    log('nearest fine-tune neighbour', nn_ft_scope, f'{time.monotonic() - t1:.0f}s')
    len_set = {x.strip() for x in open(P['len_smiles'], encoding='utf-8') if x.strip()}
    in_len = np.array([isinstance(smiles[i], str) and smiles[i] in len_set for i in range(K)])

    # 8. formula proxy in the public pool (window +-10 ppm around the true neutral mass, answer removed)
    pm = pool.monoisotopic_mass.to_numpy(float)
    ok = np.isfinite(pm)
    order = np.argsort(pm[ok], kind='stable')
    pm_s = pm[ok][order]
    pk_s = pool.inchikey14.to_numpy(dtype=object)[ok][order]
    pf_s = pool.formula.to_numpy(dtype=object)[ok][order]
    pp_s = (pool.log1p_substances.fillna(0).to_numpy(float) + pool.log1p_pubmed.fillna(0).to_numpy(float))[ok][order]
    fx = {}
    for i in panel_idx:
        mi = mass[i]
        lo, hi = np.searchsorted(pm_s, mi * (1 - WIN_PPM * 1e-6)), np.searchsorted(pm_s, mi * (1 + WIN_PPM * 1e-6), side='right')
        mine = {IK[i], plain[i], metric[i]}
        ft_c = canon_formula(formula[i])
        forms, n_iso, best, best_pop, answer_in_pool = set(), 0, None, -1.0, False
        for j in range(lo, hi):
            if pk_s[j] in mine:
                answer_in_pool = True
                continue
            c = canon_formula(pf_s[j])
            if c is None:
                continue
            forms.add(c)
            n_iso += c == ft_c
            if pp_s[j] > best_pop:
                best_pop, best = pp_s[j], c
        fx[i] = dict(n_formulas=len(forms), unique=(len(forms) == 1 and ft_c in forms), isomers=n_iso, fpop=(best == ft_c) if best is not None else None,
                     empty=len(forms) == 0, answer_in_pool=answer_in_pool)
    log('formula proxy done')

    # 9. per-identity table and descriptors
    rows = []
    for i in panel_idx:
        strata = [s for s, msk in (('P1', P1), ('T', T), ('X', X)) if msk[i]]
        rows.append(dict(i=int(i), inchikey14=IK[i], metric_key=metric[i], estratos=';'.join(strata), heavy=int(heavy[i]), formula=formula[i],
                         mass=round(float(mass[i]), 4), np_coconut=bool(coc[i]), np_lotus=bool(lot[i]), np_npatlas=bool(npa[i]), lotus_kingdom=kd[i],
                         in_len_model=bool(in_len[i]), scaffold_seen_finetune=bool(scaf_seen[i]), nn_msg_train=round(float(nn_msg[i]), 3),
                         nn_finetune=(round(float(nn_ft[i]), 3) if np.isfinite(nn_ft[i]) else None), finetune_fold=('test' if in_ft_test[i] else 'absent'),
                         n_formulas_window=fx[i]['n_formulas'], formula_unique_window=fx[i]['unique'], isomers_in_pool=fx[i]['isomers'],
                         fpop_is_true=fx[i]['fpop'], window_empty=fx[i]['empty'], answer_in_pool=fx[i]['answer_in_pool'],
                         half=('A' if H(scaf[i]) % 2 == 0 else 'B'), order=rank_of[i]))
    tab = pd.DataFrame(rows)

    # spectra-level descriptors per stratum (re-read only the panel identities' metadata rows)
    keyset = set(tab.inchikey14)
    t2 = pq.read_table(P['train'], columns=['ingest_lib', 'inchikey14', 'ionization_mode', 'instrument_type', 'adduct', 'precursor_error_ppm', 'num_peaks',
                                             'collision_energy_orig'], filters=[('inchikey14', 'in', sorted(keyset))], use_threads=False).to_pandas()
    t2 = t2[t2.inchikey14.isin(keyset)].copy()
    t2['pos'] = t2.ionization_mode.astype(str).str.lower().str.startswith('pos')
    t2['elig'] = t2.pos & t2.adduct.isin(SUP6) & np.isfinite(t2.precursor_error_ppm) & (t2.precursor_error_ppm.abs() <= PPM_MAX) & (t2.num_peaks >= PEAKS_MIN)
    t2['g'] = np.where(t2.ingest_lib == ENVEDA180, 'T', np.where(t2.ingest_lib == NPX, 'X', 'P1'))
    desc = {}
    per_id = {}
    for s in ('P1', 'T', 'X'):
        ids = set(tab.inchikey14[tab.estratos.str.contains(s)])
        sub = t2[(t2.g == s) & t2.inchikey14.isin(ids)]
        el = sub[sub.elig]
        g = el.groupby('inchikey14')
        n_el_id = g.size()
        libs_id = g.ingest_lib.agg(lambda x: ';'.join(sorted(set(map(str, x)))))
        add_id = g.adduct.agg(lambda x: ';'.join(f'{a}:{n}' for a, n in sorted(collections.Counter(map(str, x)).items())))
        ins_id = g.instrument_type.agg(lambda x: ';'.join(sorted(set(map(str, x)))))
        pol = sub.groupby('inchikey14').pos.agg(lambda x: 'solo_positivo' if x.all() else ('mixta' if x.any() else 'solo_negativo'))
        per_id[s] = dict(n=n_el_id, libs=libs_id, adducts=add_id, instruments=ins_id, pos_rows=sub[sub.pos].groupby('inchikey14').size(),
                         neg_rows=sub[~sub.pos].groupby('inchikey14').size(), polarity=pol)
        tb = tab[tab.estratos.str.contains(s)]
        nn = tb.nn_msg_train
        desc[s] = dict(
            identities=int(len(tb)), eligible_spectra=int(len(el)),
            eligible_spectra_by_library=counts(el.ingest_lib.astype(str)), identities_by_library_with_eligible=counts(libs_id.str.split(';').explode()),
            eligible_spectra_by_adduct=counts(el.adduct.astype(str)), identities_by_adduct_set=counts(g.adduct.agg(lambda x: '+'.join(sorted(set(map(str, x))))), 10),
            eligible_spectra_by_instrument=counts(el.instrument_type.astype(str), 10),
            identities_by_main_instrument=counts(g.instrument_type.agg(lambda x: pd.Series(list(map(str, x))).value_counts().index[0]), 10),
            collision_energy_top=counts(el.collision_energy_orig.astype(str), 10),
            polarity_mix_all_spectra_in_stratum_libraries=counts(pol),
            eligible_spectra_per_identity=q(n_el_id.values),
            eligible_spectra_per_identity_bins=dict(one=int((n_el_id == 1).sum()), two=int((n_el_id == 2).sum()), three_four=int(((n_el_id >= 3) & (n_el_id <= 4)).sum()),
                                                    five_plus=int((n_el_id >= 5).sum())),
            heavy_atoms=q(tb.heavy.values),
            heavy_bins={'8-14': int((tb.heavy < 15).sum()), '15-19': int(((tb.heavy >= 15) & (tb.heavy < 20)).sum()), '20-24': int(((tb.heavy >= 20) & (tb.heavy < 25)).sum()),
                        '25-30': int((tb.heavy >= 25).sum())},
            np_lotus=int(tb.np_lotus.sum()), np_coconut=int(tb.np_coconut.sum()), np_npatlas=int(tb.np_npatlas.sum()),
            lotus_kingdom=counts(tb.lotus_kingdom.replace('', 'sin_LOTUS')),
            nn_msg_train={'<0.5': int((nn < 0.5).sum()), '0.5-0.7': int(((nn >= 0.5) & (nn < 0.7)).sum()), '>=0.7': int((nn >= 0.7).sum()), 'median': float(nn.median()) if len(nn) else None},
            scaffold_seen_finetune=int(tb.scaffold_seen_finetune.sum()),
            nn_finetune=dict(scope=nn_ft_scope, measured=int(tb.nn_finetune.notna().sum()), ge_0_7=int((tb.nn_finetune >= 0.7).sum()), median=float(tb.nn_finetune.median()) if tb.nn_finetune.notna().any() else None),
            in_len_model=int(tb.in_len_model.sum()),
            finetune_fold=counts(tb.finetune_fold),
            formula_proxy=dict(answer_in_pool=int(tb.answer_in_pool.sum()), window_empty_without_answer=int(tb.window_empty.sum()),
                               true_formula_unique_in_window=int(tb.formula_unique_window.sum()), true_formula_has_pool_isomer=int((tb.isomers_in_pool > 0).sum()),
                               fpop_is_true=int((tb.fpop_is_true == True).sum()), fpop_defined=int(tb.fpop_is_true.notna().sum()),  # noqa: E712
                               n_formulas_window=q(tb.n_formulas_window.values)),
            halves=counts(tb.half),
            strict=int(((~tb.scaffold_seen_finetune) & (tb.nn_msg_train < 0.7)).sum()),
        )
        log(f'stratum {s}:', desc[s]['identities'], 'identities,', desc[s]['eligible_spectra'], 'eligible spectra')
    census['panels'] = desc

    # 10. break-even and power
    be = r10b_breakeven(rng)
    for nm in ('B1_weak_all', 'B2_weak_np', 'ref_all_lists', 'ref_all_np_lists'):
        b = be[nm]
        log(f"break-even {nm}: n {b['n']} | absent {b['p_absent']:.3f} | pi* no-v1 {b['v1_not_inserted']['pi_star']:.4f} {b['v1_not_inserted']['pi_star_ci95']}"
            f" | pi* v1 {b['v1_inserted']['pi_star']:.4f} | global {b['v1_not_inserted']['pi_star_global_ARCHITECTURES']:.4f}")
    p1_strict = int(desc['P1']['strict'])
    n_avail = {'P1': int(desc['P1']['identities']), 'P1_strict': p1_strict, 'P1_plus_T_plus_X': int(ext['P1_or_T_or_X_unique'])}
    power = dict(breakeven=be, power=run_power(be, n_avail), available=n_avail)

    # 11. outputs
    out = tab.copy()
    for s in ('P1', 'T', 'X'):
        d = per_id[s]
        out[f'n_esp_eleg_{s}'] = out.inchikey14.map(d['n']).fillna(0).astype(int)
    def pick(row, key):
        for s in row.estratos.split(';'):
            v = per_id[s][key].get(row.inchikey14)
            if v is not None and v == v:
                return v
        return None
    out['bibliotecas'] = [';'.join(sorted({x for s in r.estratos.split(';') for x in str(per_id[s]['libs'].get(r.inchikey14, '')).split(';') if x})) for r in out.itertuples()]
    out['aductos_eleg'] = [pick(r, 'adducts') for r in out.itertuples()]
    out['instrumentos_eleg'] = [pick(r, 'instruments') for r in out.itertuples()]
    out['polaridad'] = [pick(r, 'polarity') for r in out.itertuples()]
    out['p1_estricto'] = out.estratos.str.contains('P1') & ~out.scaffold_seen_finetune & (out.nn_msg_train < 0.7)
    keep = ['inchikey14', 'metric_key', 'estratos', 'p1_estricto', 'half', 'order', 'bibliotecas', 'n_esp_eleg_P1', 'n_esp_eleg_T', 'n_esp_eleg_X', 'aductos_eleg',
            'instrumentos_eleg', 'polaridad', 'heavy', 'formula', 'mass', 'np_coconut', 'np_lotus', 'np_npatlas', 'lotus_kingdom', 'nn_msg_train', 'nn_finetune',
            'scaffold_seen_finetune', 'in_len_model', 'finetune_fold', 'n_formulas_window', 'formula_unique_window', 'isomers_in_pool', 'fpop_is_true',
            'window_empty', 'answer_in_pool']
    out = out[keep].sort_values(['estratos', 'order'])
    out.to_csv(RES / 'p1_keys.csv', index=False, encoding='utf-8', lineterminator='\n')
    cand = pd.DataFrame(dict(inchikey14=IK, metric_key=metric, plain_key=plain, np=is_np, np_coconut=coc, np_lotus=lot, np_npatlas=npa, in_msg=in_msg, in_msg_json=in_msg_a,
                             in_msg_mist_labels=in_msg_b, in_nplib1=in_can, seen_by_finetune=ft_seen, finetune_test=in_ft_test, n_elig_P1libs=n_el[0], n_elig_enveda180=n_el[1],
                             n_elig_npexamples=n_el[2], n_pos_supported_P1libs=n_ps[0], heavy=heavy, struct_core=struct_core, P1=P1, T=T, X=X))
    cand = cand[need | P1 | T | X]
    pq.write_table(pa.Table.from_pandas(cand, preserve_index=False), RES / 'p1_candidates.parquet', compression='zstd')
    census['outputs'] = dict(p1_keys_rows=int(len(out)), p1_keys_bytes=(RES / 'p1_keys.csv').stat().st_size, candidates_rows=int(len(cand)))
    census['input_sha256'] = hashes
    census['elapsed_seconds'] = round(time.monotonic() - T0, 1)
    (RES / 'census.json').write_text(json.dumps(census, indent=1, default=str), encoding='utf-8')
    (RES / 'power.json').write_text(json.dumps(power, indent=1, default=str), encoding='utf-8')
    log('written', census['outputs'])
    if power['power'].get('primary'):
        log('PRIMARY', power['power']['primary'])
    return census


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
        (RUN / 'run.json').write_text(json.dumps(dict(
            script='census.py', script_sha256=sha256(Path(__file__)), started_utc=STAMP, seconds=round(time.monotonic() - T0, 1), exit_code=code, seed=SEED,
            threads=1, gpu=False, python=sys.version, platform=platform.platform(), versions=dict(numpy=np.__version__, pandas=pd.__version__, pyarrow=pa.__version__,
                                                                                                 rdkit=rdBase.rdkitVersion, scipy=scipy.__version__),
            params=dict(adducts=SUP6, ppm_max=PPM_MAX, peaks_min=PEAKS_MIN, heavy=[HEAVY_MIN, HEAVY_MAX], window_ppm=WIN_PPM, pi1_grid=PI1_GRID, c_grid=C_GRID,
                        primary=PRIMARY, nmax=NMAX)), indent=1), encoding='utf-8')
    sys.exit(code)
