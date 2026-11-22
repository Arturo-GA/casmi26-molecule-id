"""HR stage: score the pipeline's candidate lists with the exact-mass binned model(s).

Reads the evidence table the public pipeline exports (molecule_id, smiles, baseline_rank, processed) and the query
spectra it used, and writes one score per (molecule_id, smiles). Every hr_*.pt next to a .json in <model_dir> is one
ensemble member; members are averaged at the logit level. Candidate fingerprints are computed on the official
metric normal form with a wall-clock budget: structures not finished in time fall back to the parsed form.

usage: python hr_stage.py <model_dir> <evidence.parquet> <queries.parquet> <out.parquet> [device] [fp_seconds] [procs]
"""
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hr_model as HM  # noqa: E402


def _fp_task(arg):
    smiles, bits, selected = arg
    f = HM.fingerprint(smiles, bits, selected)
    return smiles, (None if f is None else np.packbits(f))


def _fp_plain(smiles, bits, selected=None):
    """Fallback without tautomer canonicalisation (stereo does not enter these fingerprints)."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    if selected is not None:
        r = HM.raw_multi_fingerprint(smiles, normal=False)
        if r is None:
            return None
        a = np.zeros(bits, np.uint8)
        a[:len(selected)] = r[np.asarray(selected)]
        return np.packbits(a)
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    a = np.zeros(bits, np.uint8)
    a[list(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits).GetFingerprint(m).GetOnBits())] = 1
    return np.packbits(a)


def fingerprints_with_deadline(smiles, bits, seconds, procs, selected=None):
    """{smiles: packed uint8 or None}, number that fell back to the parsed form."""
    out, t0 = {}, time.time()
    pool = multiprocessing.Pool(procs)
    try:
        it = pool.imap_unordered(_fp_task, [(s, bits, selected) for s in smiles], chunksize=1)
        while len(out) < len(smiles):
            left = seconds - (time.time() - t0)
            if left <= 0:
                break
            try:
                s, f = it.next(timeout=left)
            except (multiprocessing.TimeoutError, StopIteration):
                break
            out[s] = f
    finally:
        pool.terminate()
        pool.join()
    late = [s for s in smiles if s not in out]
    for s in late:
        out[s] = _fp_plain(s, bits, selected)
    return out, len(late)


def main(model_dir, evidence, queries, output, device='cuda', fp_seconds='900', procs='4'):
    t0 = time.time()
    torch.set_num_threads(4)
    # only the HR members (hr_*.pt): the dataset also carries other models (for example eprior.pt)
    paths = sorted(p for p in Path(model_dir).rglob('hr_*.pt') if p.with_suffix('.json').is_file()
                   and 'bits' in json.loads(p.with_suffix('.json').read_text(encoding='utf-8')))
    assert paths, f'no HR model under {model_dir}'
    bits, selected = HM.ensemble_layout([json.loads(p.with_suffix('.json').read_text(encoding='utf-8')) for p in paths])
    ev = pd.read_parquet(evidence)
    ev['molecule_id'] = ev.molecule_id.astype(str)
    q = pd.read_parquet(queries)
    q['molecule_id'] = q.molecule_id.astype(str)
    rows_of = {m: g.to_dict('records') for m, g in q.groupby('molecule_id', sort=False)}
    active = ev[ev.processed.astype(bool)] if 'processed' in ev.columns else ev
    uniq = list(dict.fromkeys(active.smiles.astype(str)))
    # worker processes are created before any model is loaded (no CUDA context is forked)
    fps, late = fingerprints_with_deadline(uniq, bits, float(fp_seconds), int(procs), selected)
    print('HR FINGERPRINTS', len(uniq), 'structures,', late, 'on the fallback form,',
          sum(v is None for v in fps.values()), 'unparsable', f'{time.time() - t0:.0f}s', flush=True)
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    models = [HM.load_model(p, device) for p in paths]
    print('HR MODELS', [p.name for p in paths], 'bits', bits, 'device', device, flush=True)
    parts, n_ok = [], 0
    active_ids = set(active.molecule_id)
    for mid, g in ev.groupby('molecule_id', sort=False):
        g = g[['molecule_id', 'smiles']].copy()
        g['hr_score'] = np.nan
        g['hr_ok'] = False
        rows = [r for r in rows_of.get(mid, []) if r.get('ms2_mzs') is not None and len(r['ms2_mzs']) > 0]
        if rows and mid in active_ids:
            try:
                have = np.array([fps.get(s) is not None for s in g.smiles.astype(str)])
                if have.any():
                    f = np.stack([np.unpackbits(fps[s])[:bits] if h else np.zeros(bits, np.uint8)
                                  for s, h in zip(g.smiles.astype(str), have)])
                    s = HM.molecule_scores(models, rows, f, have, device)
                    if np.isfinite(s[have]).all():
                        g['hr_score'] = s
                        g['hr_ok'] = True
                        n_ok += 1
            except (ValueError, TypeError, RuntimeError) as exc:
                print('HR molecule failed', mid, type(exc).__name__, str(exc)[:120], flush=True)
        parts.append(g)
    res = pd.concat(parts, ignore_index=True)
    assert len(res) == len(ev)
    res.to_parquet(output, index=False)
    Path(str(output) + '.info.json').write_text(json.dumps(dict(
        models=[p.name for p in paths], bits=bits, molecules=int(ev.molecule_id.nunique()), molecules_scored=n_ok,
        structures=len(uniq), fallback_form=late, seconds=time.time() - t0), indent=1))
    print('HR SCORED', n_ok, 'of', ev.molecule_id.nunique(), 'molecules', res.shape, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
