# K1 — A/B of under-used data columns on the PUBLIC spectrum-candidate scorer recipe.
# Model, loss, sampling and diagnostic are those of the public training kit sanpier/casmi-spectrum-model-v1
# (Saner Turhaner, Apache-2.0), also used by popwenman/casmi26-scorer-train-v80. Only the INPUTS change per arm:
#   C0  kit inputs verbatim (peaks, precursor, mean CE, polarity, adduct)
#   T0  + collision-energy structure: min CE, max CE, number of merged energies (the kit only sees the mean,
#        so a stepped 20/40/60 spectrum is indistinguishable from a single 40 eV one)
#   T1  + absolute intensity: per-peak log ion count (normalised intensity x base_peak_intensity),
#        log BPI, log TIC, log number of peaks
#   T2  + molecule context: which adducts/polarities the same molecule shows, precursor survival and
#        intensity change across collision energies, positive/negative intensity ratio (thinned like the test)
#   T3  T0 + T1 + T2
# Holdout stage only (no full refit): nothing here is meant for submission. Private, no internet.
import collections, hashlib, json, math, os, random, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

T0 = time.time()


def log(*a):
    print(*a, f'[{time.time() - T0:.0f}s]', flush=True)


KAGGLE = Path('/kaggle/input').exists()
if KAGGLE:
    TRAIN_PATH = sorted(Path('/kaggle/input').rglob('train.parquet'))[0]
    WORK = Path('/kaggle/working')
else:
    TRAIN_PATH = Path(os.environ['CASMI_TRAIN'])
    WORK = Path(os.environ['CASMI_WORK'])
WORK.mkdir(parents=True, exist_ok=True)
SMOKE = bool(int(os.environ.get('K1_SMOKE', '0')))
if SMOKE:
    EPOCHS, STEPS, N_VAL = 2, 40, 200

import torch
from torch import nn
from torch.nn import functional as F

log('ENV python', sys.version.split()[0], 'torch', torch.__version__, 'cuda',
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE', 'seed', SEED, 'arms', ARMS, 'epochs', EPOCHS)
try:
    from rdkit import rdBase
except ImportError:
    wh = sorted(Path('/kaggle/input').rglob('rdkit-*.whl'))
    assert wh, 'rdkit wheel dataset not attached'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wh[0].parent), 'rdkit==2026.03.3'], check=True)
    from rdkit import rdBase
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')

# ------------------------------------------------------------------ kit constants (verbatim)
CFG = dict(seed=20261023, fp_bits=2048, max_peaks=96, min_peaks=3, width=192, heads=6, layers=3, embedding=192,
           dropout=0.1, temperature=0.1, aux_weight=0.5, fp_score_weight=2.0, batch_size=96, hard_negatives=16,
           negative_pool=128, lr=0.0002, weight_decay=0.01, val_fraction=0.1, val_candidates=256)
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M+Cl]-', '[M+FA-H]-', '[M+H-H2O]+', '[M+2H]2+', '[M-2H]2-']
A7 = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']   # adducts of the visible test
K = CFG['max_peaks']
P_KEEP = 0.68        # per-spectrum retention of the visible test relative to the library (measured)
N_VARIANTS = 3
MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.972071, 'P': 30.97376163,
        'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'Si': 27.9769265325, 'B': 11.0093054,
        'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668, 'As': 74.9215965}
FRE = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(f):
    return sum(MONO.get(e, 0.0) * (int(n) if n else 1) for e, n in FRE.findall(f.split('+')[0].split('-')[0]))


# ------------------------------------------------------------------ PREP (vectorised; same features as the kit)
def prepare():
    pf = pq.ParquetFile(TRAIN_PATH)
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'ionization_mode', 'adduct',
            'precursor_mz', 'base_peak_intensity', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    extra = bool(globals().get('EXTRA_COLS', False))     # local analyses only; never set on Kaggle
    if extra:
        cols += ['collision_energy_orig', 'num_peaks']
    n_total = pf.metadata.num_rows
    xfile = WORK / 'peaks.bin'
    meta_parts, frame_parts = [], []
    written = 0
    with open(xfile, 'wb') as fx:
        for rg in range(pf.num_row_groups if not SMOKE else 3):
            tb = pf.read_row_group(rg, columns=cols)
            mz_l = tb['ms2_mzs'].combine_chunks()
            it_l = tb['ms2_normalized_intensities'].combine_chunks()
            off = mz_l.offsets.to_numpy().astype(np.int64)
            off = off - off[0]
            mz = mz_l.values.to_numpy(zero_copy_only=False).astype(np.float64)
            it = it_l.values.to_numpy(zero_copy_only=False).astype(np.float64)
            n = np.diff(off)
            nrow = len(n)
            pmz = tb['precursor_mz'].to_numpy(zero_copy_only=False).astype(np.float64)
            bpi = tb['base_peak_intensity'].to_numpy(zero_copy_only=False).astype(np.float64)
            good = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
            itg = np.where(good, it, 0.0)
            start = off[:-1]
            safe = np.minimum(start, max(len(itg) - 1, 0))
            red = lambda v: np.where(n > 0, np.add.reduceat(v, safe), 0.0)  # noqa: E731
            sum_int = red(itg)
            pm = np.repeat(pmz, n)
            prec_int = red(itg * (np.abs(mz - pm) <= np.maximum(0.01, pm * 10e-6)))
            n_good = red(good.astype(np.float64))
            seg = np.repeat(np.arange(nrow), n)
            order = np.lexsort((-itg, seg))
            seg_s = seg[order]
            rank = np.arange(len(order)) - start[seg_s]
            keep = (rank < K) & good[order]
            mzK = np.zeros((nrow, K), np.float64)
            itK = np.zeros((nrow, K), np.float64)
            mzK[seg_s[keep], rank[keep]] = mz[order[keep]]
            itK[seg_s[keep], rank[keep]] = it[order[keep]]
            idx = np.argsort(np.where(mzK > 0, mzK, np.inf), axis=1, kind='stable')
            mzK = np.take_along_axis(mzK, idx, 1)
            itK = np.take_along_axis(itK, idx, 1)
            length = (mzK > 0).sum(1)
            itK = itK / np.maximum(itK.max(1, keepdims=True), 1e-12)
            valid = mzK > 0
            bknown = np.isfinite(bpi) & (bpi > 0)
            b = np.where(bknown, bpi, 0.0)
            x = np.zeros((nrow, K, 5), np.float32)
            x[:, :, 0] = mzK / 1000
            x[:, :, 1] = np.sqrt(itK)
            x[:, :, 2] = np.log1p(100 * itK) / np.log(101)
            x[:, :, 3] = np.where(valid, (pmz[:, None] - mzK) / 1000, 0.0)
            x[:, :, 4] = np.where(valid, np.log10(itK * b[:, None] + 1.0) / 8.0, 0.0)
            ce = tb['collision_energy_ev'].to_pylist()
            ev = np.array([float(np.mean(c)) if c else np.nan for c in ce])
            ce_cat = np.array([('st' if len(c) > 1 else str(int(round(abs(c[0]))))) if c else 'na' for c in ce])
            known = np.isfinite(ev).astype(np.float32)
            mode = np.array(tb['ionization_mode'].to_pylist())
            adduct = np.array(tb['adduct'].to_pylist())
            pol = np.where(mode == 'positive', 1.0, np.where(mode == 'negative', -1.0, 0.0)).astype(np.float32)
            tic = np.where(bknown, np.log10(np.maximum(b * sum_int, 1.0)), np.nan)
            meta = np.zeros((nrow, 11), np.float32)
            meta[:, 0] = pmz / 1000                                        # --- kit inputs [0:4]
            meta[:, 1] = np.clip(np.nan_to_num(ev, nan=0.0), 0, 500) / 100
            meta[:, 2] = known
            meta[:, 3] = pol
            meta[:, 4] = np.array([min(abs(v) for v in c) if c else 0.0 for c in ce]) / 100   # --- CE structure [4:7]
            meta[:, 5] = np.array([max(abs(v) for v in c) if c else 0.0 for c in ce]) / 100
            meta[:, 6] = np.array([min(len(c), 6) if c else 0 for c in ce]) / 3.0
            meta[:, 7] = np.where(bknown, np.log10(np.maximum(b, 1.0)) / 8.0, 0.0)             # --- absolute [7:11]
            meta[:, 8] = bknown
            meta[:, 9] = np.where(bknown, np.nan_to_num(tic) / 8.0, 0.0)
            meta[:, 10] = np.where(bknown, np.log10(np.maximum(n_good, 1.0)) / 4.0, 0.0)
            ok = np.isfinite(pmz) & (pmz > 0) & (length >= CFG['min_peaks'])
            x[ok].astype('<f2').tofile(fx)
            meta_parts.append(meta[ok])
            fr = pd.DataFrame({'lib': np.array(tb['ingest_lib'].to_pylist())[ok], 'key': np.array(tb['inchikey14'].to_pylist())[ok],
                               'smiles': np.array(tb['normalized_smiles'].to_pylist())[ok],
                               'formula': np.array(tb['molecular_formula'].to_pylist())[ok],
                               'adduct': adduct[ok], 'ce_cat': ce_cat[ok], 'length': length[ok], 'tic': tic[ok],
                               'lsurv': np.log10(prec_int[ok] / np.maximum(sum_int[ok], 1e-12) + 1e-4), 'pol': pol[ok]})
            if extra:
                fr['collision_energy_orig'] = np.array(tb['collision_energy_orig'].to_pylist(), dtype=object)[ok]
                fr['n_peaks'] = tb['num_peaks'].to_numpy(zero_copy_only=False)[ok]
                fr['base_peak_intensity'] = bpi[ok]
            frame_parts.append(fr)
            written += int(ok.sum())
            log(f'PREP rg {rg}: kept {int(ok.sum())}/{nrow}')
    spec = pd.concat(frame_parts, ignore_index=True)
    meta = np.concatenate(meta_parts)
    assert len(spec) == written == len(meta)
    mol = spec.drop_duplicates('key')[['key', 'smiles', 'formula']].sort_values('key').reset_index(drop=True)
    lookup = pd.Series(np.arange(len(mol)), index=mol.key.values)
    spec['mol_idx'] = lookup[spec.key.values].values
    spec['adduct_id'] = [ADDUCTS.index(a) + 1 if a in ADDUCTS else 0 for a in spec.adduct.values]
    mol['mass'] = [formula_mass(f) for f in mol.formula.values]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=CFG['fp_bits'])
    fps = np.zeros((len(mol), CFG['fp_bits']), np.uint8)
    bad = 0
    for i, s in enumerate(mol.smiles.values):
        m = Chem.MolFromSmiles(s)
        if m is None:
            bad += 1
            continue
        fps[i] = gen.GetFingerprintAsNumPy(m)
    log('PREP molecules', len(mol), 'unparsed', bad, 'spectra', len(spec))
    # split: the kit's random molecular holdout (fixed hash, shared by every arm and seed) + all np-examples
    order = sorted(mol.key.values, key=lambda k: hashlib.sha256((str(CFG['seed']) + k).encode()).hexdigest())
    hold = set(order[:max(2, int(len(order) * CFG['val_fraction']))])
    np_keys = set(spec.loc[spec.lib == 'enveda-np-examples', 'key'])
    mol['is_np'] = mol.key.isin(np_keys)
    mol['split'] = np.where(mol.key.isin(hold) | mol.is_np, 'validation', 'train')
    # ---- molecule context per (molecule, library): thinned like the visible test
    grp = spec.key.values + '|' + spec.lib.values
    gcodes, guniq = pd.factorize(grp)
    spec['grp'] = gcodes
    ng = len(guniq)
    D = 26
    rng = np.random.default_rng(12345)
    ctx = np.zeros((N_VARIANTS + 1, ng, D), np.float32)
    keepv = np.zeros((N_VARIANTS + 1, len(spec)), bool)
    for v in range(N_VARIANTS + 1):
        kp = np.ones(len(spec), bool) if v == 0 else rng.random(len(spec)) < P_KEEP
        keepv[v] = kp
        s = spec[kp]
        c = ctx[v]
        for j, a in enumerate(A7):
            g = s.grp.values[s.adduct.values == a]
            c[np.unique(g), j] = 1.0
        c[np.unique(s.grp.values[s.pol.values > 0]), 7] = 1.0
        c[np.unique(s.grp.values[s.pol.values < 0]), 8] = 1.0
        cnt = np.bincount(s.grp.values, minlength=ng)
        c[:, 9] = np.log2(np.maximum(cnt, 1)) / 4.0

        def piv(adduct, ce, col):
            z = s[(s.adduct.values == adduct) & (s.ce_cat.values == ce)]
            return z.groupby('grp')[col].mean().reindex(np.arange(ng)).values

        def put(k, val):
            m = np.isfinite(val)
            c[m, k] = np.clip(val[m], -6, 6)
            c[m, k + 1] = 1.0

        put(10, piv('[M+H]+', '20', 'lsurv') / 4.0)
        put(12, piv('[M+H]+', '40', 'lsurv') / 4.0)
        put(14, piv('[M+H]+', '20', 'tic') - piv('[M+H]+', '40', 'tic'))
        put(16, piv('[M+H]+', '40', 'tic') - piv('[M+H]+', '60', 'tic'))
        put(18, piv('[M-H]-', '20', 'lsurv') / 4.0)
        put(20, piv('[M-H]-', '40', 'lsurv') / 4.0)
        put(22, piv('[M-H]-', '40', 'tic') - piv('[M-H]-', '60', 'tic'))
        put(24, (piv('[M+H]+', '40', 'tic') - piv('[M-H]-', '40', 'tic')) / 2.0)
    log('PREP context groups', ng, 'dims', D)
    return spec, mol, fps, meta, ctx, keepv


# ------------------------------------------------------------------ model (kit architecture, widened inputs per arm)
class SpectrumCandidateModel(nn.Module):
    def __init__(self, cfg, use_ce, use_abs, use_ctx, ctx_dim):
        super().__init__()
        d = cfg['width']
        self.cfg, self.use_abs, self.use_ctx = cfg, use_abs, use_ctx
        self.meta_cols = [0, 1, 2, 3] + ([4, 5, 6] if use_ce else []) + ([7, 8, 9, 10] if use_abs else [])
        self.register_buffer('freq', 2. ** torch.arange(10).float())
        self.peak = nn.Linear(44 + (1 if use_abs else 0), d)
        self.meta = nn.Sequential(nn.Linear(len(self.meta_cols), d), nn.GELU(), nn.Linear(d, d))
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, d), nn.GELU(), nn.Linear(d, d)) if use_ctx else None
        self.adduct = nn.Embedding(11, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, cfg['heads'], d * 4, cfg['dropout'], batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg['layers'], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, cfg['embedding'])
        self.fp_head = nn.Linear(d, cfg['fp_bits'])
        self.molecule = nn.Sequential(nn.Linear(cfg['fp_bits'], 512), nn.GELU(), nn.Dropout(cfg['dropout']), nn.Linear(512, cfg['embedding']))

    def encode_spectra(self, x, lengths, meta, adduct, ctx):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
        base = x if self.use_abs else x[:, :, :4]
        p = torch.cat([base, a.sin().flatten(2), a.cos().flatten(2)], -1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta[:, self.meta_cols])[:, None] + self.adduct(adduct)[:, None]
        if self.ctx is not None:
            cls = cls + self.ctx(ctx)[:, None]
        tokens = torch.cat([cls, tokens], 1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp):
        return F.normalize(self.molecule(fp), dim=-1)


def hard_pools(mass_values, formulas, allowed, count):
    """Kit logic: same-formula identities first, then nearest in mass (only allowed identities)."""
    allowed = np.asarray(allowed)
    groups = collections.defaultdict(list)
    for i in allowed:
        groups[formulas[i]].append(int(i))
    order = allowed[np.argsort(mass_values[allowed], kind='stable')]
    masses = mass_values[order]
    pools = {}
    for i in allowed:
        same = [j for j in groups[formulas[i]] if j != i]
        pos = int(np.searchsorted(masses, mass_values[i]))
        nearby = order[max(0, pos - count):min(len(order), pos + count + 1)]
        nearby = nearby[np.argsort(np.abs(mass_values[nearby] - mass_values[i]), kind='stable')].tolist()
        seen = {int(i)}
        out = []
        for j in same + nearby:
            if j not in seen:
                seen.add(j)
                out.append(j)
            if len(out) >= count:
                break
        pools[int(i)] = np.asarray(out, np.int64)
    return pools


def main():
    cfg = CFG
    spec, mol, fps, meta, ctx, keepv = prepare()
    n = len(spec)
    xmm = np.memmap(WORK / 'peaks.bin', mode='r', dtype='<f2', shape=(n, K, 5))
    device = torch.device('cuda')
    lengths = spec.length.values
    adduct_id = spec.adduct_id.values
    grp = spec.grp.values
    mol_idx = spec.mol_idx.values
    a7_idx = np.array([A7.index(a) if a in A7 else -1 for a in spec.adduct.values])
    by_mol = {int(i): g for i, g in pd.Series(np.arange(n)).groupby(mol_idx).indices.items()}
    train_ids = np.where(mol.split.eq('train'))[0]
    val_ids = np.where(mol.split.eq('validation') & ~mol.is_np)[0]
    np_ids = np.where(mol.is_np)[0]
    mass_values, formulas = mol.mass.values, mol.formula.values
    log('SPLIT train', len(train_ids), 'val', len(val_ids), 'np', len(np_ids))
    pools = hard_pools(mass_values, formulas, train_ids, cfg['negative_pool'])
    log('POOLS train done')
    rs = np.random.default_rng(777)
    val_pick = np.sort(rs.choice(val_ids, min(N_VAL, len(val_ids)), replace=False))
    need = np.concatenate([val_pick, np_ids])
    all_pools = hard_pools(mass_values, formulas, np.arange(len(mol)), cfg['val_candidates'] - 1) if not SMOKE else \
        {int(i): np.setdiff1d(rs.choice(len(mol), 255, replace=False), [i]) for i in need}
    cands = {int(i): np.r_[i, all_pools[int(i)]] for i in need}
    del all_pools
    log('CANDIDATES done', len(cands))
    is_e180 = (spec.lib.values == 'enveda-180')
    is_npx = (spec.lib.values == 'enveda-np-examples')
    is_a7 = a7_idx >= 0

    def batch(rows, variant, augment=False):
        x = torch.tensor(np.asarray(xmm[rows]), device=device, dtype=torch.float32)
        if augment:  # kit augmentation: intensity jitter only
            it = (x[:, :, 1].square() * torch.exp(.08 * torch.randn_like(x[:, :, 1]))).clamp_min(0)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            x[:, :, 1] = it.sqrt()
            x[:, :, 2] = torch.log1p(100 * it) / np.log(101)
        c = ctx[variant, grp[rows]].copy()
        own = a7_idx[rows]
        has = own >= 0
        c[np.where(has)[0], own[has]] = 1.0     # the spectrum being scored is always part of its own context
        return (x, torch.tensor(lengths[rows], device=device, dtype=torch.long), torch.tensor(meta[rows], device=device),
                torch.tensor(adduct_id[rows], device=device, dtype=torch.long), torch.tensor(c, device=device))

    @torch.inference_mode()
    def validate(model, ids, row_filter, variant):
        model.eval()
        out = []
        for i in ids:
            sr = by_mol[int(i)]
            sr = sr[row_filter[sr]]
            if not len(sr):
                continue
            zsum = 0
            psum = 0
            for st in range(0, len(sr), 256):
                z, p = model.encode_spectra(*batch(sr[st:st + 256], variant))
                zsum = zsum + z.sum(0)
                psum = psum + p.sum(0)
            ids_c = cands[int(i)]
            fp = torch.tensor(fps[ids_c], device=device, dtype=torch.float32)
            scores = ((model.encode_molecules(fp) @ (zsum / len(sr))) / cfg['temperature']
                      + cfg['fp_score_weight'] * (fp @ (psum / len(sr))) / cfg['fp_bits']).cpu().numpy()
            rank = 1 + int(np.sum(scores[1:] >= scores[0]))     # pessimistic ties, as in the kit
            out.append((int(i), rank, len(sr)))
        return pd.DataFrame(out, columns=['mol', 'rank', 'n_spec'])

    def summarize(fr):
        return dict(n=int(len(fr)), mrr25=float(np.where(fr['rank'] <= 25, 1 / fr['rank'], 0).mean()), top1=float((fr['rank'] == 1).mean()))

    ev_sets = {
        'KIT_ALL': (val_pick, np.ones(n, bool), 0),                       # the kit's own diagnostic: every spectrum
        'E180_THIN': (val_pick, is_e180 & is_a7 & keepv[1], 1),           # test-like: timsTOF, test adducts, thinned
        'NP': (np_ids, is_npx, 0),                                        # natural-product examples (never trained on)
    }
    results = {}
    for arm in ARMS.split(','):
        if time.time() - T0 > DEADLINE_H * 3600:      # never start an arm that cannot finish inside the session
            log('DEADLINE reached; arm not started:', arm)
            results[arm] = 'NOT_RUN_DEADLINE'
            continue
        use_ce, use_abs, use_ctx = arm in ('T0', 'T3'), arm in ('T1', 'T3'), arm in ('T2', 'T3')
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        rng = np.random.default_rng(SEED)
        model = SpectrumCandidateModel(cfg, use_ce, use_abs, use_ctx, ctx.shape[2]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        scaler = torch.amp.GradScaler('cuda')
        counts = fps[train_ids].sum(0).astype(np.float64)
        pos_weight = torch.tensor(np.clip((len(train_ids) - counts) / (counts + 1), 1, 20), device=device, dtype=torch.float32)
        hist = []
        t_arm = time.time()
        for ep in range(1, EPOCHS + 1):
            model.train()
            losses = []
            for _ in range(STEPS):
                bid = rng.choice(train_ids, cfg['batch_size'], replace=False)
                sr = np.array([rng.choice(by_mol[int(i)]) for i in bid])
                neg = np.stack([rng.choice(pools[int(i)], cfg['hard_negatives'], replace=len(pools[int(i)]) < cfg['hard_negatives']) for i in bid])
                fp = torch.tensor(fps[bid], device=device, dtype=torch.float32)
                negfp = torch.tensor(fps[neg.reshape(-1)], device=device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    z, pred = model.encode_spectra(*batch(sr, int(rng.integers(1, N_VARIANTS + 1)), augment=True))
                    m = model.encode_molecules(fp)
                    nm = model.encode_molecules(negfp).reshape(len(bid), cfg['hard_negatives'], -1)
                    positive = z @ m.T / cfg['temperature']
                    negative = torch.einsum('bd,bkd->bk', z, nm) / cfg['temperature']
                    dup = np.isin(neg, bid)
                    for r in range(len(neg)):
                        seen = set()
                        for j, k in enumerate(neg[r]):
                            if int(k) in seen:
                                dup[r, j] = True
                            seen.add(int(k))
                    negative = negative.masked_fill(torch.tensor(dup, device=device), float('-inf'))
                    retrieval = F.cross_entropy(torch.cat([positive, negative], 1), torch.arange(len(bid), device=device))
                    auxiliary = F.binary_cross_entropy_with_logits(pred, fp, pos_weight=pos_weight)
                    loss = retrieval + cfg['aux_weight'] * auxiliary
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(opt)
                scaler.update()
                losses.append(float(loss.detach()))
            rec = dict(epoch=ep, loss=float(np.mean(losses)), seconds=round(time.time() - t_arm))
            if ep % EVAL_EVERY == 0 or ep == EPOCHS:
                for name, (ids, filt, variant) in ev_sets.items():
                    fr = validate(model, ids, filt, variant)
                    rec[name] = summarize(fr)
                    if ep == EPOCHS:
                        fr.to_csv(WORK / f'ranks_{arm}_{name}_seed{SEED}.csv', index=False)
            hist.append(rec)
            log('ARM', arm, json.dumps(rec))
        results[arm] = hist
        (WORK / f'k1_results_seed{SEED}.json').write_text(json.dumps(results, indent=1))
        del model, opt, scaler
        torch.cuda.empty_cache()
    mol[['key', 'is_np', 'split']].to_parquet(WORK / 'molecules.parquet')
    del xmm
    try:
        (WORK / 'peaks.bin').unlink()
    except OSError as exc:
        log('peaks.bin not removed', repr(exc)[:80])
    log('K1_DONE')


main()
