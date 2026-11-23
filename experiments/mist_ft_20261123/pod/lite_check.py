"""MIST-FT, pod side: does the standalone notebook module (mist_lite.py + mist_scaled/) reproduce mist_fp.py?

  python lite_check.py out/mist_ft_Z.pt io/fp_H_Z.npz in/I_test.parquet in/mist_formulas.parquet [N]
Compares the molecule-level probabilities of N held-out molecules (formula tag "true") with the reference file.
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, '/workspace/mist/lite')
import mist_lite as ML  # noqa: E402

ck, ref, spectra, formulas = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 400
model = ML.load_model(ck)
z = np.load(ref)
sp = pd.read_parquet(spectra)
fm = pd.read_parquet(formulas)
fm = fm[fm.tag == 'true']
pos = {(m, t): i for i, (m, t) in enumerate(zip(z['molecule_id'], z['tag'])) if z['ok'][i]}
by = {k: list(zip(g.adduct, g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities)) for k, g in sp.groupby('molecule_id', sort=False)}
t0 = time.time()
gap, same, done = [], 0, 0
for r in fm.head(n).itertuples(index=False):
    if (r.molecule_id, 'true') not in pos:
        continue
    p = ML.predict(model, by[r.molecule_id], [r.formula]).get(r.formula)
    q = z['p_spec'][pos[(r.molecule_id, 'true')]].astype(np.float32)
    if p is None:
        print('no prediction for', r.molecule_id)
        continue
    gap.append(float(np.abs(p - q).max()))
    same += int(((p >= ML.THR) == (q >= ML.THR)).all())
    done += 1
print(f'molecules {done} | max abs probability gap: median {np.median(gap):.5f}, max {np.max(gap):.5f} | identical bits {same}/{done} | {time.time() - t0:.1f} s')
print('LITE_CHECK_DONE')
