"""E2 / EXTLIB-T3: ExtLib tier 3 (MassBank, cosine [c, 0.72)) inserted at rank 3 by a late cell. See PROTOCOL.txt.

    .venv/Scripts/python.exe -I -B -X utf8 experiments/extlib_tier3_20261126/run.py [tag]

Panels: (a) R10b (1,312 external GNPS queries with the final lists of the public 0.501 base; 50/50 split by key hash:
half 0 chooses the cutoff, half 1 confirms), (b) the 250 organizer NP examples (upper bound, no lists), (c) 2,000 enveda-180
molecules (seed 0, as EXTLIB-MB) for false firings. Writes runs/<UTC>_<tag>/: run.json, execution.log, metrics.json and the
per-molecule tables. CPU, one thread, no GPU, no Kaggle, no model weights.
"""
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common_t3 as T  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else 'main'
SEED = 0                      # enveda-180 sample, as EXTLIB-MB
BOOT_SEED, BOOT_N = 20261126, 4000
SALT = 'E2-T3-20261126|'
R10B = ROOT / 'experiments/r10b_external_np_0501'
OUT = R10B / 'outputs/raw0501_runpod_l40s_fp16_empty_pool_v2'
MB = ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
TRAIN = ROOT / 'data/train.parquet'
POOL_META = ROOT / 'experiments/g0_remaining_catalogues_20261116/data/assets/casmi26-v2-pool/pool_meta.parquet'
NAT = ROOT / 'experiments/g0_remaining_catalogues_20261116/data/np/natural_products.parquet'
GEN_DIR = ROOT / 'experiments/gen_insert_20261123'
EXTLIB_MB_RUN = ROOT / 'experiments/extlib_massbank_20261124/runs/20261124T233616Z_np_y_e180_v2'
PEAK_COLS = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
             'ms2_normalized_intensities']
GEN_TAU = 0.7
LIMA = ZoneInfo('America/Lima')
T0 = time.time()


class Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for f in self.s:
            f.write(x)
            f.flush()

    def flush(self):
        for f in self.s:
            f.flush()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def git(*a):
    try:
        r = subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True, timeout=60)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def boot_ci(x, seed=BOOT_SEED, n=BOOT_N):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


# ------------------------------------------------------------------ per-molecule matching
def match_molecule(queries, refs, M_veto, truth_plain, tier_a, tier_b):
    t = time.perf_counter()
    (c, n, mode, j), reach, n_cmp = T.best_match(queries, refs, truth_plain)
    rec = dict(best_cos=float(c), matched=int(n), reachable=bool(reach), n_cmp=int(n_cmp), M_veto=M_veto)
    if mode is not None:
        R = refs[mode]
        smi, mass = str(R['smi'][j]), float(R['mass'][j])
        ek = T.ext_key(smi)
        rec.update(match_smiles=smi, match_mass=mass, match_ext_key=ek, veto_ok=bool(T.veto_ok(mass, M_veto)),
                   g1_e180x=bool(ek is not None and (ek in tier_a or ek in tier_b)),
                   g1_tier=('A' if ek in tier_a else 'B' if ek in tier_b else ''),
                   match_mkey=T.metric_key(smi) if c >= 0.5 else None)
    else:
        rec.update(match_smiles=None, match_mass=np.nan, match_ext_key=None, veto_ok=False, g1_e180x=False, g1_tier='',
                   match_mkey=None)
    rec['ms'] = (time.perf_counter() - t) * 1000.0
    return rec


def queries_from(rows, prec_col):
    qs, ads, precs, pos = [], [], [], []
    for r in rows.itertuples(index=False):
        p = float(getattr(r, prec_col))
        m, i = T.prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, p)
        qs.append(dict(mode=T.mode_of(r.ionization_mode), prec=p, mz=m, it=i))
        ads.append(str(r.adduct)); precs.append(p); pos.append(T.mode_of(r.ionization_mode) == 1)
    return qs, ads, precs, pos


# ------------------------------------------------------------------ panels
def panel_r10b(refs, tier_a, tier_b, limit=None):
    lab = pd.DataFrame(json.load(open(R10B / 'panel/labels/all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    q = pd.read_parquet(R10B / 'panel/inference/queries.parquet')
    if limit is not None:                    # smoke test of the code only
        q = q[q.molecule_id.isin(list(dict.fromkeys(q.molecule_id))[:limit])]
    sub = dict(pd.read_csv(OUT / 'submission.csv', dtype=str, keep_default_na=False).values)
    pre = dict(pd.read_csv(OUT / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
    apr = dict(pd.read_csv(OUT / 'submission_pre_aprior.csv', dtype=str, keep_default_na=False).values)
    ev = pd.read_parquet(OUT / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key', 'library_max'])
    kmap = {(a, b): c for a, b, c in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
    lm = ev.groupby('molecule_id').library_max.max().to_dict()
    lists = {m: s.split(';') for m, s in sub.items()}
    keys = {m: [kmap[(m, x)] for x in L] for m, L in lists.items()}
    leaders = Counter(k[0] for k in keys.values())
    recs = []
    for mid, g in q.groupby('molecule_id', sort=False):
        qs, ads, precs, pos = queries_from(g, 'precursor_mz')
        L = lab.loc[mid]
        rec = match_molecule(qs, refs, T.veto_mass(ads, precs), L.plain_key, tier_a, tier_b)
        k = keys[mid]
        tk = L.key
        lmv = lm.get(mid, np.nan)
        lmv = 0.0 if lmv is None or not np.isfinite(lmv) else float(lmv)
        rec.update(molecule_id=mid, half=int(hashlib.sha256((SALT + tk).encode()).hexdigest(), 16) % 2,
                   np_status=L.np_status, cohort=L.cohort, n_spectra=len(qs), adducts='|'.join(sorted(set(ads))),
                   truth_key=tk, truth_rank=T.truth_rank(k, tk), list_len=len(k), library_max=lmv,
                   ext_changed=bool(pre[mid].split(';')[:2] != apr[mid].split(';')[:2]),
                   all_positive=bool(all(pos)),
                   weak_group=bool(lmv < 0.825 and pre[mid].split(';')[0] == apr[mid].split(';')[0] and all(pos)))
        mk = rec['match_mkey']
        rec['g2_leader_elsewhere'] = bool(mk is not None and leaders[mk] - int(k[0] == mk) > 0)
        rec['correct_structure'] = bool(mk is not None and mk == tk)
        rec['in_domain'] = bool(rec['best_cos'] < T.TIER2_TAU and lmv < T.LIB_TAU and not rec['ext_changed'])
        recs.append(rec)
    df = pd.DataFrame(recs)
    assert limit is not None or len(df) == len(lists) == 1312, len(df)
    return df, keys, lists


def load_train_panel(filters):
    d = pq.read_table(TRAIN, columns=PEAK_COLS, filters=filters).to_pandas()
    return T.with_convention(d, 'hidden')


def panel_train(d, refs, tier_a, tier_b, name):
    recs = []
    for k, g in d.groupby('inchikey14', sort=False):
        qs, ads, precs, pos = queries_from(g, 'prec')
        rec = match_molecule(qs, refs, T.veto_mass(ads, precs), k, tier_a, tier_b)
        tk = T.metric_key(g.normalized_smiles.iloc[0]) if rec['best_cos'] >= 0.5 else None
        rec.update(inchikey14=k, n_spectra=len(qs), adducts='|'.join(sorted(set(ads))), truth_key=tk,
                   correct_structure=bool(rec['match_mkey'] is not None and rec['match_mkey'] == tk),
                   in_domain=bool(rec['best_cos'] < T.TIER2_TAU), g2_leader_elsewhere=False)
        recs.append(rec)
    df = pd.DataFrame(recs)
    log(f'{name}: {len(df)} moleculas, {len(d)} espectros')
    return df


# ------------------------------------------------------------------ the rule
def decides(r, c, guards):
    if not r['in_domain'] or not (c <= r['best_cos'] < T.TIER2_TAU) or not r['veto_ok'] or r['match_mkey'] is None:
        return False
    if guards and (r['g1_e180x'] or r['g2_leader_elsewhere']):
        return False
    return True


def eval_r10b(df, keys, c, guards):
    """Per molecule: action ('', null, move, insert), delta reciprocal rank, correct."""
    act, d_rr, corr = [], [], []
    for r in df.to_dict('records'):
        if not decides(r, c, guards):
            act.append(''); d_rr.append(0.0); corr.append(False)
            continue
        k = keys[r['molecule_id']]
        new, a = T.apply_t3(k, r['match_mkey'])
        act.append(a)
        d_rr.append(T.rr(new, r['truth_key']) - T.rr(k, r['truth_key']))
        corr.append(bool(r['correct_structure']))
    return np.array(act, dtype=object), np.array(d_rr), np.array(corr)


def summarize_r10b(df, act, d_rr, corr, mask):
    a, d, c = act[mask], d_rr[mask], corr[mask]
    eff = (a == 'move') | (a == 'insert')
    dec = a != ''
    tr = df.truth_rank.to_numpy()[mask]
    wrong_cost = eff & ~c & np.array([t is not None and np.isfinite(t) and 3 <= t <= 25 for t in tr])
    n_eff = int(eff.sum())
    return dict(lists=int(mask.sum()), decisions=int(dec.sum()), null=int((a == 'null').sum()),
                null_truth=int(((a == 'null') & c).sum()), effective=n_eff, inserted=int((a == 'insert').sum()),
                moved=int((a == 'move').sum()), new_correct=int((eff & c).sum()), wrong=int((eff & ~c).sum()),
                wrong_with_cost=int(wrong_cost.sum()), precision=(float((eff & c).sum() / n_eff) if n_eff else None),
                delta_mrr_sum=float(d.sum()), delta_mrr_mean=float(d.mean()) if len(d) else 0.0, delta_mrr_ci95=boot_ci(d),
                up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()))


def summarize_train(df, c, guards):
    dec = np.array([decides(r, c, guards) for r in df.to_dict('records')])
    corr = df.correct_structure.to_numpy()
    n = len(df)
    return dict(molecules=n, decisions=int(dec.sum()), correct=int((dec & corr).sum()), wrong=int((dec & ~corr).sum()),
                precision=(float((dec & corr).sum() / dec.sum()) if dec.sum() else None),
                wrong_per_100=float((dec & ~corr).sum() / n * 100.0), decisions_per_100=float(dec.sum() / n * 100.0))


# ------------------------------------------------------------------ secondary reads
def gen_v1_decisions(mids, lists):
    """GEN v1 as submitted (32 samples, tau 0.7, insert only, leader formula F1) on R10b lists: -> {mid: (insert?, smiles)}."""
    forms = pd.read_parquet(GEN_DIR / 'private/formulas_R.parquet').set_index('molecule_id')
    need = set(mids)
    gen = {}
    for p in sorted(glob.glob(str(GEN_DIR / 'results/gen_out_R_*.jsonl'))):
        for line in Path(p).read_text().splitlines():
            try:
                j = json.loads(line)
            except Exception:
                continue
            if j['molecule_id'] not in need:
                continue
            arm, f = j['variant'].split('|')[:2]
            gen[(j['molecule_id'], arm, f)] = j
    out = {}
    for m in mids:
        rec = gen.get((m, 'M050', forms.loc[m, 'F1'])) if m in forms.index else None
        if rec is None:
            out[m] = (False, None)
            continue
        c = []
        for smi, _, tani, ok, key, bc in rec['preds']:
            cb = sum(nb for bi, nb in bc if bi < 1)
            if cb > 0 and ok:
                c.append((tani, cb, smi, key))
        c.sort(key=lambda x: (-x[0], -x[1]))
        if not c or len(lists[m]) < 2 or c[0][0] < GEN_TAU:
            out[m] = (False, c[0][2] if c else None)
            continue
        have = {T.ext_key(s) for s in lists[m]}
        out[m] = (c[0][3] not in have, c[0][2])
    return out


def replica_vs_extlib_mb(np_df, e_df):
    out = {}
    for name, df, f in (('np', np_df, 'np_decisions.csv'), ('e180', e_df, 'e180_decisions.csv')):
        x = pd.read_csv(EXTLIB_MB_RUN / f)
        x = x[x.arm == 'B1'].set_index('inchikey14')
        j = df.set_index('inchikey14').join(x[['best_cos', 'matched', 'match_key']], rsuffix='_mb', how='outer')
        both = j.best_cos.notna() & j.best_cos_mb.notna()
        dc = (j.best_cos.round(4) - j.best_cos_mb).abs()
        mk = j.match_ext_key.fillna('') == j.match_key.fillna('')
        out[name] = dict(molecules_mine=int(df.inchikey14.nunique()), molecules_extlib_mb=int(len(x)), same_set=bool(both.sum() == len(x) == len(df)),
                         cos_max_abs_diff=float(dc[both].max()), cos_diff_gt_1e4=int((dc[both] > 1e-4).sum()),
                         match_key_differs=int((~mk[both] & (j.best_cos[both] > 0)).sum()))
    return out


# ------------------------------------------------------------------ main
def main():
    stamp = datetime.now(timezone.utc)
    run_dir = HERE / 'runs' / (stamp.strftime('%Y%m%dT%H%M%SZ') + f'_{TAG}')
    run_dir.mkdir(parents=True)
    logf = open(run_dir / 'execution.log', 'w', encoding='utf-8')
    sys.stdout = Tee(sys.__stdout__, logf)
    sys.stderr = Tee(sys.__stderr__, logf)
    from importlib import metadata
    vers = {'python': platform.python_version()}
    for p in ('numpy', 'pandas', 'pyarrow', 'rdkit'):
        try:
            vers[p] = metadata.version(p)
        except Exception:
            pass
    record = dict(run_id=run_dir.name, experiment=HERE.name, script='run.py', script_sha256=sha(__file__),
                  common_sha256=sha(HERE / 'common_t3.py'), protocol_sha256=sha(HERE / 'PROTOCOL.txt'), seed=SEED,
                  boot_seed=BOOT_SEED, threads=1, gpu=False, params=dict(grid=list(T.GRID), upper=T.TIER2_TAU, salt=SALT),
                  start_utc=stamp.isoformat(timespec='seconds'), start_peru=stamp.astimezone(LIMA).strftime('%Y-%m-%d %H:%M:%S'),
                  git_commit=git('rev-parse', 'HEAD'), interpreter=sys.executable, versions=vers, status='RUNNING')
    (run_dir / 'run.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    code = 1
    try:
        metrics = run(run_dir)
        code = 0
    finally:
        record.update(status='COMPLETE' if code == 0 else 'FAILED', exit_code=code, elapsed_seconds=round(time.time() - T0, 1),
                      end_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        (run_dir / 'run.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    log(f'[{record["status"]}] {run_dir.relative_to(ROOT)} ({record["elapsed_seconds"]} s)')


def run(run_dir):
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in (MB, POOL_META, NAT, OUT / 'submission.csv', OUT / 'submission_pre_apex_extlib.csv',
                                                          OUT / 'submission_pre_aprior.csv', OUT / 'final_candidate_evidence.parquet',
                                                          R10B / 'panel/labels/all_labels.json', R10B / 'panel/inference/queries.parquet')}
    inputs['data/train.parquet'] = dict(bytes=TRAIN.stat().st_size, mtime=TRAIN.stat().st_mtime)
    t = time.time()
    refs, mb_info = T.load_massbank_b1(MB)
    mb_info['seconds'] = round(time.time() - t, 1)
    log(f'MassBank B1: {mb_info}')
    t = time.time()
    tier_a, tier_b, ex_info = T.e180x_sets(TRAIN, POOL_META, NAT)
    ex_info['seconds'] = round(time.time() - t, 1)
    log(f'E180X: {ex_info}')
    # (a) R10b
    t = time.time()
    r10, keys, lists = panel_r10b(refs, tier_a, tier_b)
    log(f'R10b: {len(r10)} listas ({time.time() - t:.1f} s); mitades {r10.half.value_counts().sort_index().to_dict()}')
    # (b) NP examples
    t = time.time()
    npx = load_train_panel([('ingest_lib', '=', 'enveda-np-examples')])
    np_df = panel_train(npx, refs, tier_a, tier_b, 'ejemplos NP')
    np_s = time.time() - t
    # (c) enveda-180 (sample exactly as EXTLIB-MB)
    t = time.time()
    ek = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14'], filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas().inchikey14.drop_duplicates()
    sample = set(ek.sample(2000, random_state=SEED))
    e = load_train_panel([('ingest_lib', '=', 'enveda-180'), ('inchikey14', 'in', sorted(sample))])
    e_df = panel_train(e, refs, tier_a, tier_b, 'enveda-180')
    e_s = time.time() - t
    # ---- equilibrium of rank 3 from the base lists
    ranks = r10.truth_rank.to_numpy()
    halves = {'selection': r10.half.to_numpy() == 0, 'confirmation': r10.half.to_numpy() == 1, 'all': np.ones(len(r10), bool)}
    eq = {h: T.equilibrium([None if (x is None or not np.isfinite(x)) else int(x) for x in ranks[m]]) for h, m in halves.items()}
    log('equilibrio del puesto 3: ' + json.dumps({h: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()} for h, d in eq.items()}))
    # ---- grid
    is_np = r10.np_status.to_numpy() == 'natural_product'
    grid = {}
    for variant, guards in (('principal', True), ('sin_guardas', False)):
        for c in T.GRID:
            act, d_rr, corr = eval_r10b(r10, keys, c, guards)
            row = {h: summarize_r10b(r10, act, d_rr, corr, m) for h, m in halves.items()}
            row['np_stratum_all'] = summarize_r10b(r10, act, d_rr, corr, is_np)
            row['np_stratum_confirmation'] = summarize_r10b(r10, act, d_rr, corr, is_np & halves['confirmation'])
            row['np_examples'] = summarize_train(np_df, c, guards)
            row['enveda180'] = summarize_train(e_df, c, guards)
            grid[f'{variant}|{c:.2f}'] = row
    for variant in ('principal', 'sin_guardas'):
        log(f'--- {variant}')
        for c in T.GRID:
            g = grid[f'{variant}|{c:.2f}']
            s, f, n, e180 = g['selection'], g['confirmation'], g['np_examples'], g['enveda180']
            log(f"c={c:.2f} | ELECCION dec {s['decisions']} efect {s['effective']} nuevas {s['new_correct']} equiv {s['wrong']} dMRR {s['delta_mrr_sum']:+.4f}"
                f" | CONFIRM dec {f['decisions']} efect {f['effective']} nuevas {f['new_correct']} equiv {f['wrong']} (con coste {f['wrong_with_cost']}) prec {f['precision']} dMRR {f['delta_mrr_sum']:+.4f}"
                f" | NP-R10b dMRR {g['np_stratum_all']['delta_mrr_sum']:+.4f} | NP250 dec {n['decisions']} ok {n['correct']} | e180 dec {e180['decisions']} falsos/100 {e180['wrong_per_100']:.2f}")
    # ---- choice of the cutoff on the selection half (principal rule)
    sel = [(grid[f'principal|{c:.2f}']['selection']['delta_mrr_sum'], c) for c in T.GRID]
    best_val = max(v for v, _ in sel)
    c_star = max(c for v, c in sel if v == best_val) if best_val > 0 else None
    log(f'eleccion del corte: {[(c, round(v, 5)) for v, c in sel]} -> c* = {c_star}')
    crit = None
    decision = 'NO PASA'
    if c_star is not None:
        g = grid[f'principal|{c_star:.2f}']
        f = g['confirmation']
        p_star = eq['confirmation']['p_star']
        c1 = f['new_correct'] >= 4
        c2 = f['precision'] is not None and f['precision'] > p_star and f['delta_mrr_sum'] > 0
        c3 = g['enveda180']['wrong_per_100'] <= 1.5
        c4 = g['np_stratum_all']['delta_mrr_sum'] >= 0 and g['np_examples']['precision'] is not None and g['np_examples']['precision'] > p_star
        crit = dict(c_star=c_star, p_star_confirmation=p_star, cond1_new_correct_ge4=bool(c1), cond2_precision_and_dmrr=bool(c2),
                    cond3_e180_false_le_1_5=bool(c3), cond4_np_guard=bool(c4),
                    values=dict(new_correct=f['new_correct'], precision=f['precision'], delta_mrr_sum=f['delta_mrr_sum'],
                                e180_false_per_100=g['enveda180']['wrong_per_100'], np_r10b_delta=g['np_stratum_all']['delta_mrr_sum'],
                                np_examples_precision=g['np_examples']['precision']))
        decision = 'PASA' if (c1 and c2 and c3 and c4) else 'NO PASA'
    else:
        crit = dict(c_star=None, note='ningun corte da cambio de MRR > 0 en la mitad de eleccion')
    log(f'CRITERIO: {json.dumps(crit)} -> {decision}')
    # ---- detail of the effective firings (principal rule) at c* and at the lowest cutoff
    detail = {}
    for c in sorted({x for x in (c_star, T.GRID[0]) if x is not None}):
        act, d_rr, corr = eval_r10b(r10, keys, c, True)
        m = (act == 'move') | (act == 'insert')
        cols = ['molecule_id', 'half', 'np_status', 'cohort', 'best_cos', 'matched', 'match_smiles', 'truth_rank', 'library_max',
                'weak_group', 'adducts']
        dd = r10.loc[m, cols].copy()
        dd['action'] = act[m]; dd['delta_rr'] = d_rr[m]; dd['correct'] = corr[m]
        detail[f'{c:.2f}'] = dd
    # ---- GEN v1 interaction (weak group lists that T3 would change after the VT: GEN restpos skips them)
    gen_read = {}
    for c, dd in detail.items():
        wk = dd[dd.weak_group]
        gd = gen_v1_decisions(list(wk.molecule_id), lists) if len(wk) else {}
        lab_key = dict(zip(r10.molecule_id, r10.truth_key))
        ins = [m for m in wk.molecule_id if gd.get(m, (False, None))[0]]
        gen_ok = [m for m in ins if T.metric_key(gd[m][1]) == lab_key[m]]
        gen_read[c] = dict(t3_effective=int(len(dd)), t3_effective_weak_group=int(len(wk)), gen_v1_would_insert=len(ins),
                           gen_v1_would_be_correct=len(gen_ok), t3_correct_there=int(wk[wk.molecule_id.isin(ins)].correct.sum()) if ins else 0,
                           weak_group_lists=int(r10.weak_group.sum()))
    log(f'GEN v1 en el grupo debil: {gen_read}')
    # ---- replica against EXTLIB-MB, reachability, timing
    rep = replica_vs_extlib_mb(np_df, e_df)
    log(f'replica frente a EXTLIB-MB (brazo B1): {rep}')
    timing = {n: dict(molecules=len(d), ms_mean=float(d.ms.mean()), ms_p95=float(d.ms.quantile(0.95)), ms_max=float(d.ms.max()),
                      comparisons_mean=float(d.n_cmp.mean()))
              for n, d in (('r10b', r10), ('np_examples', np_df), ('enveda180', e_df))}
    timing['massbank_load_s'] = mb_info['seconds']
    timing['e180x_sets_s'] = ex_info['seconds']
    timing['np_panel_s'] = round(np_s, 1)
    timing['e180_panel_s'] = round(e_s, 1)
    log(f'tiempos: {timing}')
    band = {}
    for n, d in (('r10b', r10), ('np_examples', np_df), ('enveda180', e_df)):
        b = d[(d.best_cos >= 0.60) & (d.best_cos < 0.72)]
        band[n] = dict(best_in_band=int(len(b)), in_band_correct_structure=int(b.correct_structure.sum()), veto_fail=int((~b.veto_ok).sum()),
                       g1_blocked=int(b.g1_e180x.sum()), reachable=int(d.reachable.sum()), best_ge_072=int((d.best_cos >= 0.72).sum()))
    band['r10b']['out_of_domain_in_band'] = int((~r10[(r10.best_cos >= 0.60) & (r10.best_cos < 0.72)].in_domain).sum())
    band['r10b']['g2_blocked_in_band'] = int(r10[(r10.best_cos >= 0.60) & (r10.best_cos < 0.72)].g2_leader_elsewhere.sum())
    log(f'tramo 0,60-0,72 (todas las mejores coincidencias, antes de dominio y guardas): {band}')
    metrics = dict(decision=decision, criterion=crit, c_star=c_star, equilibrium=eq, grid=grid, selection_scores=sel,
                   gen_v1_interaction=gen_read, replica_extlib_mb=rep, timing=timing, band_census=band, massbank=mb_info,
                   e180x_sets=ex_info, inputs=inputs,
                   r10b_halves={int(k): int(v) for k, v in r10.half.value_counts().sort_index().items()})
    (run_dir / 'metrics.json').write_text(json.dumps(metrics, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    drop = ['M_veto']
    r10.drop(columns=drop).to_csv(run_dir / 'r10b_molecules.csv', index=False)
    np_df.drop(columns=drop).to_csv(run_dir / 'np_molecules.csv', index=False)
    e_df.drop(columns=drop).to_csv(run_dir / 'e180_molecules.csv', index=False)
    for c, dd in detail.items():
        dd.to_csv(run_dir / f'r10b_effective_c{c}.csv', index=False)
    log(f'DECISION: {decision} (c* = {c_star})')
    return metrics


if __name__ == '__main__':
    main()
