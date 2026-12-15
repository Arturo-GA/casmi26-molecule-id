"""FRIGID-BENCH, pod side: de novo candidates from FRIGID-base given OUR fingerprint and a formula (no MIST).

  python frigid_gen.py --inp in.parquet --out out.jsonl [--n 64] [--batch 32] [--len-model len.joblib] [--smoke]
Input columns: molecule_id, variant, formula, fp_bits (list of on-bit indices of a 4096-bit radius-2 Morgan
fingerprint). Uses the repository's own sampler (src/dlm/sampler.py, Sampler.unified_conditioned_generation) with the
benchmark's settings (softmax temperature 1.0, randomness 10.0, min_add_len 2). Candidates are identified by the
first InChIKey block, checked against the requested formula and ranked by Tanimoto to the INPUT fingerprint
(never to the answer). One JSON line per input row; rows already in the output are skipped (restartable).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
REPO = Path('/workspace/frigid/FRIGID')
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO))
FEATS = ['As', 'B', 'Br', 'C', 'Cl', 'F', 'H', 'I', 'N', 'O', 'P', 'S', 'Se', 'Si']
RX = re.compile(r'([A-Z][a-z]?)(\d*)')


def counts(formula):
    d = {}
    for el, n in RX.findall(formula or ''):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d


def bits_of(mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', default='/workspace/frigid/frigid_pretrained_checkpoints/DLM.ckpt')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--randomness', type=float, default=10.0)
    ap.add_argument('--len-model', default=None)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    from dlm.sampler import Sampler
    sampler = Sampler(a.ckpt)
    lm = None
    if a.len_model:
        import joblib
        lm = joblib.load(a.len_model)                      # dict(model=..., features=[...], sigma=float)
    if a.smoke:
        smi = ['CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'O=C(O)c1ccccc1O', 'COc1ccc(C=CC(=O)O)cc1O',
               'CC(C)Cc1ccc(C(C)C(=O)O)cc1']
        rows = []
        for i, s in enumerate(smi):
            m = Chem.MolFromSmiles(s)
            rows.append(dict(molecule_id=f'S{i}', variant='true_fp', formula=CalcMolFormula(m), fp_bits=list(bits_of(m).GetOnBits()), truth=s))
        df = pd.DataFrame(rows)
    else:
        df = pd.read_parquet(a.inp)
    done = set()
    out = Path(a.out)
    if out.exists():
        for l in out.read_text().splitlines():
            try:
                j = json.loads(l)
                done.add((j['molecule_id'], j['variant']))
            except Exception:
                pass
    rng = np.random.default_rng(0)
    t_all = time.time()
    with open(out, 'a') as fh:
        for k, r in enumerate(df.itertuples(index=False)):
            if (r.molecule_id, r.variant) in done:
                continue
            t0 = time.time()
            fp = np.zeros(4096, np.float32)
            on = [int(b) for b in r.fp_bits]
            fp[on] = 1.0
            ref = DataStructs.ExplicitBitVect(4096)
            for b in on:
                ref.SetBit(b)
            want = counts(r.formula)
            mean_len = None
            if lm is not None:
                mean_len = float(lm['model'].predict([[want.get(f, 0) for f in lm['features']]])[0])
            seen, raw, attempts = {}, 0, 0
            while raw < a.n and attempts < 6:
                attempts += 1
                tl = None
                if mean_len is not None:
                    tl = [int(np.clip(round(rng.normal(mean_len, lm['sigma'])), 6, 250)) for _ in range(a.batch)]
                try:
                    gen = sampler.unified_conditioned_generation(formula=r.formula, fingerprint=fp, num_samples=a.batch, softmax_temp=a.temp,
                                                                 randomness=a.randomness, target_lengths=tl, min_add_len=2)
                except Exception as e:                       # one bad molecule must not stop the run
                    seen['__error__'] = repr(e)[:300]
                    break
                raw += a.batch
                for s in gen or []:
                    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
                    if m is None:
                        continue
                    try:
                        key = Chem.MolToInchiKey(m)[:14]
                    except Exception:
                        continue
                    if key in seen:
                        seen[key][1] += 1
                        continue
                    ok = counts(CalcMolFormula(m).replace('+', '').replace('-', '')) == want
                    seen[key] = [Chem.MolToSmiles(m), 1, float(DataStructs.TanimotoSimilarity(ref, bits_of(m))), bool(ok)]
            err = seen.pop('__error__', None)
            preds = sorted(([v[0], v[1], round(v[2], 4), v[3], key] for key, v in seen.items()), key=lambda x: (-int(x[3]), -x[2], -x[1]))
            rec = dict(molecule_id=r.molecule_id, variant=r.variant, formula=r.formula, n_bits=len(on), raw=raw, unique=len(preds),
                       formula_ok=int(sum(p[3] for p in preds)), seconds=round(time.time() - t0, 2), preds=preds[:100])
            if err:
                rec['error'] = err
            if a.smoke:
                tk = Chem.MolToInchiKey(Chem.MolFromSmiles(r.truth))[:14]
                rk = [i for i, p in enumerate(preds) if p[4] == tk]
                print(r.molecule_id, r.formula, '| unique', len(preds), '| formula ok', rec['formula_ok'], '| truth rank', (rk[0] + 1) if rk else None,
                      '| top', preds[0][:3] if preds else None, '| s', rec['seconds'], '| err', err, flush=True)
            fh.write(json.dumps(rec) + '\n')
            fh.flush()
            if not a.smoke and k % 20 == 0:
                print(k, 'of', len(df), 'rows |', round(time.time() - t_all), 's | last', rec['seconds'], 's unique', rec['unique'], 'formula ok', rec['formula_ok'], flush=True)
    print('GEN_DONE', round(time.time() - t_all), 's')


if __name__ == '__main__':
    main()
