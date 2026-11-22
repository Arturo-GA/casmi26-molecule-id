"""Exact-mass binned spectrum -> fingerprint model (HR): network, input encoding and inference helpers.

Self-contained on purpose (numpy, torch, rdkit only): the same file is embedded in the Kaggle notebook.
A spectrum is encoded as four sparse bag-of-bins blocks: fragment m/z at 0.01 Da and 0.1 Da, neutral loss
(precursor m/z - fragment m/z) at 0.01 Da and 0.1 Da, weighted by sqrt(intensity), plus a log-intensity channel
on the two fragment blocks and a small metadata vector. The output is one logit per fingerprint bit of the
molecule in the official metric normal form (stereo removed, RDKit canonical tautomer). A candidate is scored by
the sum of the logits of its on-bits (Bernoulli log-likelihood ratio up to a candidate-independent constant).
"""
import json
from pathlib import Path

import numpy as np
import torch

V_FF, V_FC, V_LF, V_LC = 100000, 10000, 50000, 5000
V = V_FF + V_FC + V_LF + V_LC
K_PEAKS = 128
N_ADDUCT = 24                      # most frequent adducts get their own slot; slot 24 = any other
N_META = N_ADDUCT + 1 + 4 + 5


class HiRes(torch.nn.Module):
    def __init__(self, n_meta=N_META, h=1024, out=4096, cw=0.1, fine=1.0):
        super().__init__()
        self.cw, self.fine = cw, fine
        self.inp = torch.nn.Linear(V, h, bias=False)
        self.inp_log = torch.nn.Linear(V_FF + V_FC, h, bias=False)
        self.meta = torch.nn.Linear(n_meta, h)
        self.body = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Dropout(0.2), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                        torch.nn.Dropout(0.2), torch.nn.Linear(h, out))

    def forward(self, mz, it, pmz, meta):
        b = mz.shape[0]
        valid = (mz > 0).float()
        itf = it.float()
        w = torch.sqrt(itf) * valid
        ff = ((mz - 20.0) / 0.01).floor().clamp(0, V_FF - 1).long()
        fc = V_FF + (mz / self.cw).floor().clamp(0, V_FC - 1).long()
        loss = pmz[:, None] - mz
        lv = valid * (loss > 0.5).float()
        lf = V_FF + V_FC + (loss / 0.01).floor().clamp(0, V_LF - 1).long()
        lc = V_FF + V_FC + V_LF + (loss / self.cw).floor().clamp(0, V_LC - 1).long()
        x = torch.zeros(b, V, device=mz.device)
        x.scatter_add_(1, torch.cat([ff, fc, lf, lc], 1), torch.cat([w * self.fine, w, w * lv * self.fine, w * lv], 1))
        lg = torch.log10(itf * 1e4 + 1.0) / 4.0 * valid
        xa = torch.zeros(b, V_FF + V_FC, device=mz.device)
        xa.scatter_add_(1, torch.cat([ff, fc], 1), torch.cat([lg * self.fine, lg], 1))
        return self.body(self.inp(x) + self.inp_log(xa) + self.meta(meta))


def augment(mz, it, sigma_da=0.002, sigma_ppm=3.0, p_drop=0.15):
    """Training-time perturbation: per-spectrum calibration shift, per-peak m/z jitter, random loss of weak peaks."""
    valid = mz > 0
    shift = 1.0 + torch.randn(mz.shape[0], 1, device=mz.device) * sigma_ppm * 1e-6
    mz2 = mz * shift + torch.randn_like(mz) * sigma_da
    keep = (torch.rand_like(mz) > p_drop * (1.0 - it.float()).clamp(0, 1)) | (it.float() >= 0.999)
    return torch.where(valid & keep, mz2, torch.zeros_like(mz)), it


# ----------------------------------------------------------------------------------------------- input encoding
def instrument_family(name):
    s = str(name or '').lower()
    if 'tims' in s:
        return 0
    if any(t in s for t in ('orbitrap', 'qft', 'itft', 'ft', 'exactive')):
        return 1
    if 'tof' in s:
        return 2
    return 3


def meta_vector(adduct, instrument_type, ce_list, ionization_mode, precursor_mz, adducts):
    """Same layout as training: adduct one-hot (24 + other), instrument family (4), CE mean/100, CE known,
    number of energies/3, polarity sign, precursor m/z / 1000."""
    v = np.zeros(N_META, np.float32)
    v[adducts.index(adduct) if adduct in adducts else N_ADDUCT] = 1.0
    v[N_ADDUCT + 1 + instrument_family(instrument_type)] = 1.0
    ce = [float(c) for c in ce_list if c is not None and np.isfinite(float(c))] if ce_list is not None else []
    o = N_ADDUCT + 5
    if ce:
        v[o] = min(max(float(np.mean(ce)), 0.0), 500.0) / 100.0
        v[o + 1] = 1.0
    v[o + 2] = min(len(ce_list) if ce_list is not None else 0, 6) / 3.0
    v[o + 3] = 1.0 if ionization_mode == 'positive' else -1.0
    v[o + 4] = float(precursor_mz) / 1000.0
    return v


def pack_peaks(mzs, its, k=K_PEAKS):
    """Top-k peaks by intensity (stable), m/z as float32 and intensity through float16 exactly as in training."""
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    order = np.argsort(-it, kind='stable')[:k]
    a = np.zeros(k, np.float32)
    b = np.zeros(k, np.float16)
    a[:len(order)] = mz[order]
    b[:len(order)] = it[order]
    return a, b


# ----------------------------------------------------------------------------------------------- structures
_TE = None


def normal_mol(smiles):
    """Official metric normal form (stereo removed, then RDKit canonical tautomer); None if unparsable."""
    global _TE
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if _TE is None:
        RDLogger.DisableLog('rdApp.*')
        _TE = rdMolStandardize.TautomerEnumerator()
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        c = Chem.Mol(m)
        Chem.RemoveStereochemistry(c)
        return _TE.Canonicalize(c)
    except Exception:  # noqa: BLE001
        return m


def fingerprint(smiles, bits=4096, selected=None):
    """uint8 [bits] fingerprint of the normal form, or None. selected=None: Morgan radius 2 folded to `bits`;
    selected = raw indices of the broad fingerprint that the model keeps (zero-padded to `bits`)."""
    from rdkit.Chem import rdFingerprintGenerator
    if selected is not None:
        r = raw_multi_fingerprint(smiles, normal=True)
        if r is None:
            return None
        a = np.zeros(bits, np.uint8)
        a[:len(selected)] = r[np.asarray(selected)]
        return a
    m = normal_mol(smiles)
    if m is None:
        return None
    a = np.zeros(bits, np.uint8)
    a[list(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits).GetFingerprint(m).GetOnBits())] = 1
    return a


def fingerprints(smiles_list, bits=4096, processes=1, selected=None):
    uniq = list(dict.fromkeys(smiles_list))
    if processes > 1 and len(uniq) > 200:
        from functools import partial
        from multiprocessing import Pool
        with Pool(processes) as pool:
            res = pool.map(partial(fingerprint, bits=bits, selected=selected), uniq, chunksize=50)
    else:
        res = [fingerprint(s, bits, selected) for s in uniq]
    return dict(zip(uniq, res))


# broad fingerprint: the public layout of casmi/chem.py (block name, raw size); the model keeps a selection of bits
MULTI_BLOCKS = [['ecfp4', 4096], ['ecfp6', 4096], ['fcfp4', 2048], ['rdk6', 2048], ['ap', 2048], ['tt', 2048], ['maccs', 167]]
MULTI_RAW_BITS = sum(n for _, n in MULTI_BLOCKS)
_GENS = None


def raw_multi_fingerprint(smiles, normal=True):
    """uint8 [MULTI_RAW_BITS]: every block on the normal form (normal=False: on the parsed molecule), or None."""
    global _GENS
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    from rdkit.Chem import rdFingerprintGenerator as g
    m = normal_mol(smiles) if normal else (Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None)
    if m is None:
        return None
    if _GENS is None:
        _GENS = dict(ecfp4=g.GetMorganGenerator(radius=2, fpSize=4096),
                     ecfp6=g.GetMorganGenerator(radius=3, fpSize=4096),
                     fcfp4=g.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),
                     rdk6=g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
                     ap=g.GetAtomPairGenerator(fpSize=2048),
                     tt=g.GetTopologicalTorsionGenerator(fpSize=2048))
    parts = []
    for name, size in MULTI_BLOCKS:
        a = np.zeros(size, np.uint8)
        fp = MACCSkeys.GenMACCSKeys(m) if name == 'maccs' else _GENS[name].GetFingerprint(m)
        a[list(fp.GetOnBits())] = 1
        parts.append(a)
    return np.concatenate(parts)


# ----------------------------------------------------------------------------------------------- inference
def save_model(net, cfg, path):
    """Half-precision weights + JSON config (adduct vocabulary, sizes)."""
    path = Path(path)
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()}, path)
    path.with_suffix('.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')


def load_model(path, device='cpu'):
    path = Path(path)
    cfg = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    net = HiRes(N_META, cfg['hidden'], cfg['bits'], cfg.get('cw', 0.1), cfg.get('fine', 1.0))
    sd = torch.load(path, map_location='cpu', weights_only=True)
    net.load_state_dict({k: v.float() for k, v in sd.items()})
    return net.to(device).eval(), cfg


@torch.inference_mode()
def spectrum_logits(nets, cfg, rows, device='cpu', batch=64):
    """rows: list of dicts with ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct, ionization_mode,
    instrument_type, collision_energy_ev. Returns float32 [n, bits]: mean over the models of the bit logits."""
    out = []
    for st in range(0, len(rows), batch):
        part = rows[st:st + batch]
        pk = [pack_peaks(r['ms2_mzs'], r['ms2_normalized_intensities']) for r in part]
        mz = torch.tensor(np.stack([p[0] for p in pk]), device=device)
        it = torch.tensor(np.stack([p[1] for p in pk]).astype(np.float32), device=device)
        pmz = torch.tensor(np.array([float(r['precursor_mz']) for r in part], np.float32), device=device)
        meta = torch.tensor(np.stack([meta_vector(r['adduct'], r.get('instrument_type'), r.get('collision_energy_ev'),
                                                  r['ionization_mode'], r['precursor_mz'], cfg['adducts'])
                                      for r in part]), device=device)
        z = torch.stack([net(mz, it, pmz, meta).float() for net in nets]).mean(0)
        out.append(z.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, cfg['bits']), np.float32)


def ensemble_layout(cfgs):
    """(bits, selected) of the candidate fingerprint that serves every member of an ensemble.
    Members are either Morgan-4096 models or broad-fingerprint models (cfg['selected']); the broad selection starts
    with the 4096 Morgan bits, so a narrower member reads the first columns of the same table."""
    wide = [c for c in cfgs if c.get('selected') is not None]
    if not wide:
        bits = {c['bits'] for c in cfgs}
        assert len(bits) == 1, bits
        return bits.pop(), None
    sel = wide[0]['selected']
    assert all(c['selected'] == sel and c['bits'] == wide[0]['bits'] for c in wide), 'members with different selections'
    assert list(sel[:4096]) == list(range(4096)), 'the selection must start with the Morgan block'
    assert all(c['bits'] == 4096 for c in cfgs if c.get('selected') is None), 'narrow members must be Morgan-4096'
    return wide[0]['bits'], sel


def score_candidates(mol_logit, fps):
    """mol_logit float32 [bits] (mean over the molecule's spectra); fps uint8 [n, bits] -> float32 [n]."""
    return fps.astype(np.float32) @ mol_logit


def molecule_scores(models, rows, fps, valid=None, device='cpu'):
    """Ensemble score of one molecule's candidates.

    models: [(net, cfg), ...]; rows: the molecule's spectra; fps uint8 [n, bits]; valid: bool [n] (parsed
    candidates). Each model scores the candidates with the mean bit logits over the spectra; the scores are
    standardised over the valid candidates of the molecule and averaged over the models (models trained with
    different losses have different logit scales). Invalid candidates get NaN.
    """
    n = len(fps)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    out = np.zeros(n, np.float64)
    if not valid.any():
        return np.full(n, np.nan)
    for net, cfg in models:
        z = spectrum_logits([net], cfg, rows, device).mean(0)
        s = score_candidates(z, fps[:, :cfg['bits']]).astype(np.float64)     # a narrow member reads the first columns
        sd = s[valid].std()
        out += (s - s[valid].mean()) / (sd if sd > 1e-9 else 1.0)
    out /= len(models)
    out[~valid] = np.nan
    return out
