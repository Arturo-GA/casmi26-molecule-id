"""P3a: normal-form fingerprints of the R10 candidates (cache for p3_r10.py).
    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p3a_r10_fps.py [bits] [procs]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hr_model as HM  # noqa: E402

if __name__ == '__main__':
    selected = None
    if len(sys.argv) > 1 and sys.argv[1] == 'multi':          # broad fingerprint of p14_multifp.py
        import json
        lay = json.loads((HERE / 'results' / 'union_fpmulti_layout.json').read_text(encoding='utf-8'))
        bits, selected = lay['bits'], lay['selected']
    else:
        bits = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    ev = pd.read_parquet(HERE.parent / 'r10_r8_confirmation_0479_gpu' / 'output' / 'neural_candidate_features.parquet',
                         columns=['smiles'])
    uniq = list(dict.fromkeys(ev.smiles))
    got = HM.fingerprints(uniq, bits, processes=procs, selected=selected)
    ok = [s for s in uniq if got[s] is not None]
    np.savez_compressed(HERE / 'results' / f'r10_fps_{bits}.npz', smiles=np.array(ok, dtype=object),
                        fp=np.packbits(np.stack([got[s] for s in ok]), axis=1))
    print('R10 candidates', len(uniq), 'parsed', len(ok), f'{time.time() - t0:.0f}s')
