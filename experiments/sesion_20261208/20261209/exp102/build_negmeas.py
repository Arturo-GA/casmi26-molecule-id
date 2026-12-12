"""Build the measurement-only kernel that scores the blind lists' negative spectra with ICEBERG + GLACIER.

This is NOT a submission kernel: it writes score files as output and nothing else. It never touches the
sealed 0.532 pipeline, and it does not modify the mounted dataset: it copies each runner into
/kaggle/working and widens only the two lines that decide coverage, so the originals keep their sha256
and the hash check of the sealed cell 43 would still pass in a submission kernel.

Widened coverage: the ms-pred 2.1 weights carry indices for [M-H]- (10), [M+Cl]- (11), [M+CHO2]- (9) and
[M+NH4]+ (4); today's COV asks for two of the six. The negative adducts also need the mode gate dropped,
since is_covered() demands mode == +1.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DST = HERE / 'kernels/negmeas'
SLUG = 'jarturo/casmi26-neg-blind-measure'

CELL = r'''
# ── Measurement only: can ICEBERG / GLACIER score the blind lists once the adduct gate is widened?
import glob, json, os, shutil, subprocess, sys, time, traceback
T0 = time.time()
BUDGET_TOTAL = 4.0 * 3600          # hard cap for the whole notebook
WORK = '/kaggle/working'

def find(pat):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pat}', recursive=True), key=len)
    return hits[0] if hits else None

ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py') or find('ice_runner.py'))
GL_PKG  = os.path.dirname(find('casmi26-glacier/**/gl_runner.py') or find('gl_runner.py'))
ITEMS   = find('neg_items.json')
print('ICE_PKG', ICE_PKG, '\nGL_PKG ', GL_PKG, '\nitems  ', ITEMS, flush=True)

NEW_COV = ("COV = ('[M+H]+', '[M+Na]+', '[M-H]-', '[M+Cl]-', '[M+CHO2]-', '[M+NH4]+')")
OLD_COV = "COV = ('[M+H]+', '[M+Na]+')"
OLD_GATE = "return bool(pos and sp.get('adduct') in COV)"
NEW_GATE = "return bool(sp.get('adduct') in COV)   # widened: the 2.1 weights cover negative adducts too"

def patched_copy(pkg, runner):
    """Copy the whole package into /kaggle/working and widen COV in the copy only."""
    dst = os.path.join(WORK, 'pkg_' + os.path.basename(pkg))
    if not os.path.isdir(dst):
        shutil.copytree(pkg, dst)
    p = os.path.join(dst, runner)
    src = open(p, encoding='utf-8').read()
    assert OLD_COV in src, f'{runner}: COV line not found - refusing to guess'
    assert OLD_GATE in src, f'{runner}: coverage gate not found - refusing to guess'
    open(p, 'w', encoding='utf-8').write(src.replace(OLD_COV, NEW_COV).replace(OLD_GATE, NEW_GATE))
    print(f'patched {p}: 2 adducts -> 6, mode gate dropped', flush=True)
    arreglar_rdkit(dst)
    return dst


def arreglar_rdkit(dst):
    """Replace a mismatched RDKit wheel in the COPIED package with one for this interpreter.

    v2 to v6 all died the same way: the package ships rdkit-2025.3.6-cp312 and the kernel runs
    Python 3.13, so the runner's own pip install raises before any molecule is scored. Pinning
    docker_image does not work on a freshly pushed kernel - it was pinned by digest in v6 and the
    log still said 3.13.16. So instead of fighting the image, this fetches a wheel that fits the
    interpreter actually running. Internet is ON for this kernel, which is allowed: it measures, it
    does not submit.

    Never fatal: if the download fails the original wheel is left exactly as it was, and the runner
    fails as before with the same message, which is no worse than today.
    """
    # The wheels are stored as *.whl.ice, renamed on purpose so a notebook glob for rdkit-*.whl can
    # never pick them up (see install_site's own docstring). v7 failed because my check required the
    # name to END in .whl, so it matched nothing and printed nothing - a detector that finds zero and
    # says zero. Hence '.whl' in f, and the replacement is written back with the same .whl.ice name.
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    for root, _dirs, files in os.walk(dst):
        ruedas = [f for f in files if 'rdkit' in f and '.whl' in f]
        if not ruedas:
            continue
        print(f'[rdkit] {root}: ruedas de rdkit presentes {ruedas}', flush=True)
        if any(tag in f for f in ruedas):
            print(f'[rdkit] ya hay una para {tag}; no toco nada', flush=True)
            continue
        # The VERSION matters, not just the tag: v8 fetched the latest (2026.09.3) and ICEBERG
        # refused it on its own - "ICEBERG needs 2025.03.x (Kekulize differs in 2026.03)". So ask
        # for the required series first and only fall back to latest, which at least gets the same
        # explicit refusal instead of a silent difference in aromaticity.
        print(f'[rdkit] ninguna sirve para {tag}; descargando', flush=True)
        tmp = os.path.join(WORK, '_rdkit_dl')
        os.makedirs(tmp, exist_ok=True)
        nuevas = []
        for spec in ('rdkit==2025.3.6', 'rdkit~=2025.3.0', 'rdkit'):
            r = subprocess.run([sys.executable, '-m', 'pip', 'download', spec,
                                '--only-binary', ':all:', '--no-deps', '-d', tmp],
                               capture_output=True, text=True)
            nuevas = [f for f in os.listdir(tmp)
                      if 'rdkit' in f and f.endswith('.whl') and tag in f]
            print(f'[rdkit] «{spec}» -> {nuevas if nuevas else "nada para " + tag}', flush=True)
            if nuevas:
                break
        if not nuevas:
            print(f'[rdkit] la descarga no dio una rueda {tag}; dejo todo como estaba.\n'
                  f'        {r.stdout[-600:]}\n        {r.stderr[-600:]}', flush=True)
            continue
        for f in ruedas:
            os.remove(os.path.join(root, f))
        for f in nuevas:
            shutil.copyfile(os.path.join(tmp, f), os.path.join(root, f + '.ice'))
        print(f'[rdkit] {root}: ahora {[f + ".ice" for f in nuevas]}, retiradas {ruedas}',
              flush=True)

# ── guard: the adducts we are about to widen to must map to the 2.1 indices, and every negative one
# must come back as a negative ion. [M+H-CH2O2]+ (index 8) looks like formate but is positive.
#     Parsed as TEXT, not imported: importing ms_pred pulls rdkit into the notebook process, and this
#     image has none. Text parsing also keeps third-party code out of this process entirely.
import re as _re
_cu = find('casmi26-iceberg/**/common/chem_utils.py') or find('common/chem_utils.py')
_lines = open(_cu, encoding='utf-8').read().splitlines()
_s = next(i for i, l in enumerate(_lines) if l.startswith('ion2onehot_pos'))
_e = next(i for i in range(_s, len(_lines)) if _lines[i].strip() == '}')
ion2onehot_pos = {}
for _l in _lines[_s + 1:_e]:
    if _l.lstrip().startswith('#'):        # the 2.0 indices are commented out: they must NOT count
        continue
    _m = _re.search(r'"(\[[^"]+)"\s*:\s*(\d+)', _l)   # the key ends in the charge, not in ']'
    if _m:
        ion2onehot_pos[_m.group(1)] = int(_m.group(2))
onehot_pos2ion = {}
for _k, _v in ion2onehot_pos.items():
    onehot_pos2ion.setdefault(_v, _k)
mx = max(ion2onehot_pos.values())
print(f'\nadduct map: {len(ion2onehot_pos)} keys, max index {mx} '
      f'({"2.1 OK" if mx == 13 else "NOT 2.1 - STOP"})', flush=True)
for a in ('[M+H]+', '[M+Na]+', '[M-H]-', '[M+Cl]-', '[M+CHO2]-', '[M+NH4]+', '[M+H-CH2O2]+'):
    i = ion2onehot_pos.get(a)
    back = onehot_pos2ion.get(i)
    sign_ok = (back or '?').endswith('-') == a.endswith('-')
    print(f'   {a:16s} -> index {i} -> {back:16s} signo {"ok" if sign_ok else "MISMATCH"}', flush=True)
assert mx == 13, 'the shipped map is not the 2.1 one; negative indices would be shifted'
for a in ('[M-H]-', '[M+Cl]-', '[M+CHO2]-'):
    assert onehot_pos2ion[ion2onehot_pos[a]].endswith('-'), f'{a} maps to a positive ion'

items = json.load(open(ITEMS, encoding='utf-8'))
print(f'{len(items)} molecules | {sum(len(i["spectra"]) for i in items)} spectra | '
      f'{sum(len(i["cands"]) for i in items)} candidates', flush=True)
inp = os.path.join(WORK, 'neg_in.json')
json.dump(items, open(inp, 'w', encoding='utf-8'))

results = {}
print('\npython of this notebook:', sys.version.split()[0], flush=True)   # the wheel is fetched to fit it
for tag, pkg, runner, extra in (('ice', ICE_PKG, 'ice_runner.py', ['--bs', '96']),
                                ('gl',  GL_PKG,  'gl_runner.py',  ['--bs', '32'])):
    out = os.path.join(WORK, f'{tag}_neg_out.json')
    try:
        dst = patched_copy(pkg, runner)
        left = max(0, int(BUDGET_TOTAL - (time.time() - T0)) - 300)
        cmd = [sys.executable, os.path.join(dst, runner), dst, inp, out,
               '--device', 'cuda', '--budget', str(min(5400, left)),
               '--site', '/kaggle/working/ice_site'] + extra
        if tag == 'gl':
            # The PATCHED copy of the ice package, not the mounted original: in v8 GLACIER still
            # died on the cp312 wheel because this pointed at the read-only mount, which the wheel
            # fix never touches. ice's own copy is made first in the loop, so it exists by now.
            ice_dst = os.path.join(WORK, 'pkg_' + os.path.basename(ICE_PKG), 'wheels')
            cmd += ['--wheels', ice_dst if os.path.isdir(ice_dst)
                    else os.path.join(ICE_PKG, 'wheels')]
        print('>>', ' '.join(cmd), flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=max(600, min(5700, left + 300)))
        print(r.stdout[-4000:], flush=True)
        if r.returncode != 0:
            print(f'{tag} stderr tail:', r.stderr[-2000:], flush=True)
    except Exception:
        traceback.print_exc()
    # the runners always leave a valid out.json, so read whatever is there
    if os.path.exists(out):
        d = json.load(open(out, encoding='utf-8'))
        n = sum(1 for m in d.values() for v in m.values() if v is not None)
        results[tag] = n
        print(f'{tag}: {len(d)} molecules, {n} non-null candidate scores', flush=True)
        meta = out + '.meta.json'
        if os.path.exists(meta):
            print(f'{tag} meta:', open(meta, encoding='utf-8').read()[:900], flush=True)
    else:
        results[tag] = 0
        print(f'{tag}: no output written', flush=True)

json.dump({'elapsed_s': round(time.time() - T0, 1), 'scored': results,
           'cov': NEW_COV}, open(os.path.join(WORK, 'neg_measure_summary.json'), 'w'), indent=2)
print('\nDONE', results, f'{time.time() - T0:.0f}s', flush=True)
'''


def main():
    DST.mkdir(parents=True, exist_ok=True)
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {},
                     'outputs': [], 'source': CELL.strip('\n').splitlines(keepends=True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                      'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    name = 'casmi26-neg-blind-measure.ipynb'
    (DST / name).write_text(json.dumps(nb, ensure_ascii=False), encoding='utf-8')
    # Metadata copied from mt8-p100, but the image pin is NOT what makes this work and should not be
    # treated as if it were. v6 carried that same docker_image pinned by digest and still ran Python
    # 3.13.16 - four runs now have landed on 3.13 regardless of the pin, so on a freshly pushed kernel
    # Kaggle ignores it. The fix is enable_internet: the notebook fetches an RDKit wheel that fits
    # whatever interpreter it got. Internet is allowed here because this kernel measures and does not
    # submit; the submission kernels stay offline.
    ref = json.loads((HERE / 'kernels/mt8p100/kernel-metadata.json').read_text(encoding='utf-8-sig'))
    meta = dict(ref)
    meta['id'] = SLUG
    meta['title'] = 'casmi26-neg-blind-measure'
    meta['code_file'] = name
    meta['enable_internet'] = True
    meta['dataset_sources'] = list(ref['dataset_sources'])
    if 'jarturo/casmi26-neg-blind' not in meta['dataset_sources']:
        meta['dataset_sources'].append('jarturo/casmi26-neg-blind')
    (DST / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'metadata: internet {meta["enable_internet"]} | gpu {meta.get("enable_gpu")} | '
          f'image ...{str(meta.get("docker_image", ""))[-12:]} (no es lo que lo arregla) | '
          f'{len(meta["dataset_sources"])} datasets')
    print(f'built {DST / name}')


if __name__ == '__main__':
    main()
