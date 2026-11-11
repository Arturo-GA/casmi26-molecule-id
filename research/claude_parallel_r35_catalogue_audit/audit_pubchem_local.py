"""Inventory of the PubChem-derived material available locally, and what expanding to it would cost.

Part 1: every local array that could serve as a mass catalogue (path, bytes, sha256, rows, dtype,
sorted?, range) and whether it carries structures (SMILES) at all.
Part 2: the remote Kaggle datasets whose inventories are stored in research/b416/inventories/,
with file sizes, so the download cost and Morgan4096 compatibility can be judged without fetching.
Part 3: how many extra candidates the local PubChemLite mass array would add to each development
query window (10/20/30 ppm), using the frozen R35 query neutrals. Answers only the cost side:
coverage cannot be tested on this panel, whose answers are all train structures.

usage: python -I audit_pubchem_local.py [project_root]
writes: counts_pubchem_local.json   (single thread, seconds)
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import sys, json, time, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
R35 = ROOT / 'experiments/r35_open_retrieval'
MASSDIR = ROOT / 'experiments/r21_signal_confirmation_gpu_v2/diagnosis/mass_catalogues'
INV = ROOT / 'research/b416/inventories'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    out = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), downloads_performed=False)
    arrays = {}
    for p in sorted(MASSDIR.glob('*.npy')):
        a = np.load(p, mmap_mode='r', allow_pickle=False)
        arrays[p.name] = dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p), rows=int(a.shape[0]),
                              dtype=str(a.dtype), sorted=bool(np.all(np.diff(np.asarray(a, float)) >= 0)),
                              min=float(np.min(a)), max=float(np.max(a)), carries_structures=False)
    out['local_mass_arrays'] = arrays
    out['local_mass_arrays_note'] = ('mass-only float arrays: no SMILES, no InChIKey, no CID, so a candidate cannot be '
                                     'scored or named from them and Morgan4096 cannot be computed; three identical '
                                     'copies exist under r21 v2 diagnosis and r21 v3/v4 upload/recovery_cache')
    remote = {}
    for p in sorted(INV.glob('*.json')):
        files = json.loads(p.read_text(encoding='utf-8-sig'))
        remote[p.stem.replace('__', '/')] = dict(files=len(files), total_bytes=int(sum(f['size'] for f in files)),
                                                 largest=sorted(({'name': f['name'], 'bytes': f['size']} for f in files),
                                                                key=lambda d: -d['bytes'])[:6])
    out['remote_kaggle_inventories'] = remote
    out['remote_note'] = ('inventories are listings only; none of these files is present locally. '
                          'A dataset mounted in a Kaggle notebook needs no local download.')
    pcl = MASSDIR / 'pubchemlite_mass.npy'
    if pcl.exists():
        masses = np.sort(np.asarray(np.load(pcl, allow_pickle=False), float))
        res = {}
        for panel in ('development', 'internal'):
            obs = np.load(R35 / f'inputs/{panel}_observed.npz', allow_pickle=False)
            neutral = obs['neutral']; prec = obs['precursor']
            per = {}
            for tol in (10, 20, 30):
                add = np.zeros(len(neutral), np.int64)
                for q in range(len(neutral)):
                    sel = []
                    for v in range(neutral.shape[1]):
                        d = prec[q, v] * tol * 1e-6
                        lo = np.searchsorted(masses, neutral[q, v] - d, 'left')
                        hi = np.searchsorted(masses, neutral[q, v] + d, 'right')
                        sel.append(np.arange(lo, hi))
                    add[q] = len(np.unique(np.concatenate(sel)))
                per[str(tol)] = dict(mean=float(add.mean()), **{f'p{k}': float(np.percentile(add, k)) for k in (50, 90, 99, 100)},
                                     queries_with_zero_added=int((add == 0).sum()))
            res[panel] = per
        out['pubchemlite_added_candidates_per_query'] = res
        out['pubchemlite_added_note'] = ('counts of extra mass-compatible rows only. These 385,760 PubChemLite candidates are '
                                         'documented as absent from COCONUT, so on this panel they can only add distractors: '
                                         'every answer here is a train structure. Their value has to be measured where the '
                                         'answer is outside train and COCONUT.')
    out['seconds'] = round(time.time() - t0, 1)
    (HERE / 'counts_pubchem_local.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    print(json.dumps({k: out[k] for k in ('local_mass_arrays', 'pubchemlite_added_candidates_per_query')}, indent=1, default=float))


if __name__ == '__main__':
    main()
