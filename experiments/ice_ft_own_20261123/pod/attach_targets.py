# ICE-FT, pod side: attach the measured spectrum (raw_spec) to every generator-predicted tree and rename
# pred_<spec> -> <spec>, which is what train_inten.py reads. This glue is not part of the shipped ms-pred copy.
#   python attach_targets.py PRED_H5_OR_GLOB DATASET_NAME OUT_H5      (several prediction files -> ONE output file)
import glob
import sys
from pathlib import Path

import numpy as np

import ms_pred.common as common

pred, name, out_h5 = sys.argv[1:4]
files = sorted(glob.glob(pred)) if any(c in pred for c in '*?[') else pred.split(',')
assert files, 'no prediction files'
z = np.load(Path('data/spec_datasets') / name / 'raw_topk.npz')
MZ, IT = z['mz'], z['it']
row = {s: i for i, s in enumerate(z['spec'].tolist())}
dst = common.PredSpecDB(out_h5, mode='w', has_probs=True, has_brokens=True, has_masses=False, has_masses_no_adduct=True,
                        has_frag_form_vecs=True, has_frags=True, has_intens=False)
n = miss = 0
for f in files:
    src = common.PredSpecDB(f, h5_persistent=True)
    for pname in list(src.get_all_names()):                  # predict_gen writes groups named pred_<spec>
        spec = pname[5:] if pname.startswith('pred_') else pname
        if spec not in row:
            miss += 1
            continue
        ces, remarks = src.get_entries(pname)
        for ce, rem in zip(ces, remarks):
            t = src.read(pname, ce, rem)
            k = IT[row[spec]] > 0
            raw = np.stack([MZ[row[spec]][k], IT[row[spec]][k]], 1).astype(np.float64)      # [n_peaks, 2]: m/z, intensity
            dst.write(spec, common.MassSpec(collision_energy=ce, root_canonical_smiles=t.root_canonical_smiles, adduct=t.adduct,
                                            probs=t.probs, brokens=t.brokens, masses_no_adduct=t.masses_no_adduct,
                                            frag_form_vecs=t.frag_form_vecs, frags=t.frags,
                                            instrument=t.meta.get('instrument'), raw_spec=raw))
            n += 1
    print(f, 'done, trees so far', n, flush=True)
dst.close()
print('trees written', n, '| predicted groups without a spectrum', miss, '| files', len(files))
