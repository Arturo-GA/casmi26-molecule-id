"""EXP100: copy the replay inputs to the pod over ssh (tar streams; no credentials leave this PC).
Layout on the pod mirrors the local replay mounts:
  /kaggle/input/datasets/<owner>/<name>        the 27 dataset sources of the submitted kernels (C:/casmi_data/datasets)
  /kaggle/input/notebooks/popwenman/...        kernel source
  /kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra   = exp92/np_input/comp (NP-free train)
  /kaggle/input/datasets/jarturo/casmi-blind-panel-607                 = exp98/in607/blind
  /root/run/run100.ipynb
Usage: python upload.py [stream ...]   (streams 1-4; default all, in parallel)"""
import json, os, shlex, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SSH = (HERE / 'runpod' / os.environ.get('SSHCMD_FILE', 'sshcmd.txt')).read_text(encoding='ascii').strip()
meta = json.loads((ROOT / 'exp98/kernels/arm1/kernel-metadata.json').read_text())
big = ['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', 'dmitriigluzdov/casmi26-pubchem-popularity-prior']
rest = [d for d in meta['dataset_sources'] if d not in big]
assert all((Path('C:/casmi_data/datasets') / d).is_dir() for d in meta['dataset_sources'])
CS = 'C:/casmi_data'
STREAMS = {
    '1': (CS, ['datasets/' + big[0]], '/kaggle/input', ''),
    '2': (CS, ['datasets/' + big[1]], '/kaggle/input', ''),
    '3': (CS, ['datasets/' + d for d in rest] + ['notebooks/popwenman/casmi26-scorer-train-v80'], '/kaggle/input', ''),
    '4': (str(ROOT / 'exp92/np_input').replace('\\', '/'), ['comp'], '/kaggle/input/competitions',
          "--transform 's,^comp,enveda-CASMI26-molecule-id-mass-spectra,'"),
    '5': (str(ROOT / 'exp98/in607').replace('\\', '/'), ['blind'], '/kaggle/input/datasets/jarturo',
          "--transform 's,^blind,casmi-blind-panel-607,'"),
}


def run(n):
    src, items, dst, tr = STREAMS[n]
    remote = f"mkdir -p {dst} && tar -xf - -C {dst} {tr} && echo STREAM{n}_OK"
    cmd = f'tar -cf - -C "{src}" ' + ' '.join(f'"{i}"' for i in items) + f' | {SSH} "{remote}"'
    log = open(HERE / f'upload_{n}.log', 'w')
    return subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)


if __name__ == '__main__':
    todo = sys.argv[1:] or list(STREAMS)
    t0 = time.time()
    procs = {n: run(n) for n in todo}
    for n, p in procs.items():
        rc = p.wait()
        print(f'stream {n} rc={rc} {time.time() - t0:.0f}s', flush=True)
