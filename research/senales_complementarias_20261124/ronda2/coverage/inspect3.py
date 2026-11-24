import numpy as np, glob
for f in sorted(glob.glob(r"C:/Kaggle/CASMI 2026/experiments/mist_ft_20261123/results/fp/*B*.npz"))[:6]:
    z = np.load(f, allow_pickle=True)
    print(f)
    for k in z.files:
        v = z[k]; print('  ', k, v.dtype, v.shape, (v[:2] if v.ndim==1 else ''))
