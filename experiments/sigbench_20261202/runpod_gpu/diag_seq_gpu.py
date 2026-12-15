"""Pod diagnostic 2: FPNet GPU vs CPU on every call of a sequential engine run (sigbench_20261202, Enmienda 21).

diag_fpnet_gpu.py showed that m_068354's FPNet inputs give CPU-equal, deterministic logits on the GPU when the molecule
is processed alone, while inside the 40-molecule run (11th molecule) the GPU result differs from the CPU and from a
repeat. This script replays the runner's engine sequence (same molecule order, same float32 bank) and checks every
bank call on the spot: GPU output (as used by the engine) vs CPU output for the same items. The sequence is run with
PyTorch's default SDPA choice, then with the MATH backend forced, then with EFFICIENT_ATTENTION forced, each in the
same process after the previous one. Prints one JSON line per call whose max |logit diff| exceeds 1e-4 and a summary
line per pass.
Usage (pod): /root/venv/bin/python -B diag_seq_gpu.py MIDS_FILE
"""
import contextlib
import json
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, '/kaggle/input/casmi26-isolayer/code')
import engine_features as EF  # noqa: E402

INP = EF.locate_inputs()
sys.path.insert(0, INP['code'])
from casmi import chem, fpnet  # noqa: E402
from casmi.engine import Engine, EngineCfg  # noqa: E402
from casmi.library import Library  # noqa: E402
from casmi.pool import Pool  # noqa: E402
from casmi.spectra import clean_peaks  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402


class Bank32(fpnet.ModelBank):
    @torch.no_grad()
    def logits_el(self, items, bs=64):
        if not items:
            return np.zeros((0, self.nbits), np.float32), np.zeros((0, 10), np.float32)
        zo, eo = [], []
        for s in range(0, len(items), bs):
            args = fpnet.collate(items[s:s + bs], self.device)
            outs = [m(*args) for m in self.models]
            zo.append(torch.stack([o[0].float() for o in outs]).mean(0).cpu().numpy())
            eo.append(torch.stack([o[1].float() for o in outs]).mean(0).cpu().numpy())
        return np.concatenate(zo), np.concatenate(eo)


def main():
    work = '/kaggle/working/work'
    L, P = Library(work), Pool(work)
    tfp = np.load(f'{work}/train_fp_sel.npy')
    paths = [f"{INP['fs']}/fpnet_fold{k}.pt" for k in range(5)]
    gpu, cpu = Bank32(paths, 'cuda'), Bank32(paths, 'cpu')
    run_gpu = gpu.logits_el
    state = dict(mid=None, calls=0, bad=[], maxd=0.0)

    def checked(items, bs=64):
        z, e = run_gpu(items, bs)
        zc, ec = cpu.logits_el(items, bs)
        d = float(np.abs(z - zc).max()) if len(z) else 0.0
        de = float(np.abs(e - ec).max()) if len(e) else 0.0
        state['calls'] += 1
        state['maxd'] = max(state['maxd'], d)
        if d > 1e-4 or de > 1e-4:
            rec = dict(mid=state['mid'], n_items=len(items), lens=[len(x['mz']) for x in items], z_maxdiff=d,
                       el_maxdiff=de, per_item=[float(v) for v in np.abs(z - zc).max(1)])
            state['bad'].append(rec)
            print(json.dumps(dict(pass_=state['pass'], **rec)), flush=True)
        return z, e

    gpu.logits_el = checked
    eng = Engine(L, P, tfp, EngineCfg(generate=False), bank=gpu)
    te = pd.read_parquet('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    mids = [m.strip() for m in open(sys.argv[1]) if m.strip()]
    by_mid = {str(k): g for k, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    passes = (('default', contextlib.nullcontext), ('math', lambda: sdpa_kernel(SDPBackend.MATH)),
              ('efficient', lambda: sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)))
    for name, ctx in passes:
        state.update(pass_=name, calls=0, bad=[], maxd=0.0)
        state['pass'] = name
        with ctx():
            for mid in mids:
                state['mid'] = mid
                spectra = EF.query_spectra(by_mid[mid], clean_peaks, set(chem.TEST_ADDUCTS))
                nm = chem.neutral_mass(np.array([s['prec'] for s in spectra]), np.array([s['adduct'] for s in spectra]))
                sp = [{k: v for k, v in s.items() if k != 'instr_type'} for s in spectra]
                eng.run(sp, float(np.nanmedian(nm)))
        print(json.dumps(dict(summary=name, molecules=len(mids), calls=state['calls'], calls_over_1e4=len(state['bad']),
                              max_logit_diff=state['maxd'], bad_mids=sorted({b['mid'] for b in state['bad']}))), flush=True)


if __name__ == '__main__':
    main()
