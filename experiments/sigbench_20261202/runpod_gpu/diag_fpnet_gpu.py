"""Pod diagnostic: FPNet logits of chosen molecules on GPU vs CPU and run to run (sigbench_20261202, Enmienda 21).

G40 and G40b (same pod, same inputs) gave different FPNet features for m_068354, so the GPU path is not deterministic
for that molecule. This script builds the engine inputs exactly as engine_features.py does (query spectra ->
Engine.run with the float32 bank), captures every item list the engine passes to the FPNet bank, and recomputes each:
  * CPU twice (reference, determinism);
  * GPU with PyTorch's default SDPA choice, five repeats;
  * GPU with the MATH and the EFFICIENT_ATTENTION SDPA backends forced, three repeats each;
  * GPU one item at a time (no padding).
Prints, per call, the max |logit diff| of each variant against the CPU and the per-item breakdown.
Usage (pod): /root/venv/bin/python -B diag_fpnet_gpu.py MID [MID ...] > diag.jsonl
"""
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
    """Same as engine_features.Bank32: no autocast, float32 on every device."""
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
    cap = []

    def capture(items, bs=64):
        cap.append([dict(x) for x in items])
        return run_gpu(items, bs)

    gpu.logits_el = capture
    eng = Engine(L, P, tfp, EngineCfg(generate=False), bank=gpu)
    te = pd.read_parquet('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    print(json.dumps(dict(torch=torch.__version__, device=torch.cuda.get_device_name(0))), flush=True)
    for mid in sys.argv[1:]:
        rows = te[te.molecule_id.astype(str) == mid]
        spectra = EF.query_spectra(rows, clean_peaks, set(chem.TEST_ADDUCTS))
        nm = chem.neutral_mass(np.array([s['prec'] for s in spectra]), np.array([s['adduct'] for s in spectra]))
        sp = [{k: v for k, v in s.items() if k != 'instr_type'} for s in spectra]
        cap.clear()
        eng.run(sp, float(np.nanmedian(nm)))
        for j, items in enumerate(cap):
            zc, _ = cpu.logits_el(items)
            zc2, _ = cpu.logits_el(items)
            res = dict(mid=mid, call=j, n_items=len(items), lens=[len(x['mz']) for x in items],
                       modes=[x['mode'] for x in items], adduct_ix=[x['adduct_ix'] for x in items],
                       n_merged=[x['n_merged'] for x in items], cpu_repeat=float(np.abs(zc2 - zc).max()))
            reps = [run_gpu(items)[0] for _ in range(5)]
            res['gpu_default_vs_cpu'] = [float(np.abs(r - zc).max()) for r in reps]
            res['gpu_default_repeat_spread'] = float(max(np.abs(r - reps[0]).max() for r in reps))
            res['per_item_gpu_default_vs_cpu'] = [float(v) for v in np.abs(reps[0] - zc).max(1)]
            for name, be in (('math', SDPBackend.MATH), ('efficient', SDPBackend.EFFICIENT_ATTENTION)):
                try:
                    with sdpa_kernel(be):
                        zz = [run_gpu(items)[0] for _ in range(3)]
                    res[f'gpu_{name}_vs_cpu'] = [float(np.abs(z - zc).max()) for z in zz]
                except Exception as e:  # a backend may refuse the inputs
                    res[f'gpu_{name}_vs_cpu'] = f'{type(e).__name__}: {e}'[:200]
            single = np.concatenate([run_gpu([x])[0] for x in items])
            res['gpu_single_items_vs_cpu'] = float(np.abs(single - zc).max())
            print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
