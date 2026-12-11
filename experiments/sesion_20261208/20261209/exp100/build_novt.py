"""EXP100b: run100.ipynb + one cell after the VT x analog agree cell (code cell 34) that puts back the lists the VT tier
received (submission_before_vt.csv), so the virtual NP tier's merge is undone while its side files (vt_lists.json,
analog_cands.json) stay for the later stages (overlay, e160, C2, Iter17, layers). P-2 showed the VT step costs -0.030 MRR
on the 294 and -0.012 on the 250 NP at first order; e160 then recovers part of it, so only a replay tells the net."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / 'run100.ipynb').read_text(encoding='utf-8'))
code = [c for c in nb['cells'] if c['cell_type'] == 'code']
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
agree = [i for i, c in enumerate(code) if '# ===== VT x ANALOG AGREEMENT (own work) =====' in src(c)]
assert len(agree) == 1, agree
cell = (
    "# EXP100b: undo the virtual NP tier's merge (restore the lists VT received); side files stay for later stages\n"
    "import shutil as _nv_sh, os as _nv_os\n"
    "_nv_src = '/kaggle/working/submission_before_vt.csv'\n"
    "if _nv_os.path.exists(_nv_src):\n"
    "    _nv_sh.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_with_vt.csv')\n"
    "    _nv_sh.copyfile(_nv_src, '/kaggle/working/submission.csv')\n"
    "    print('[exp100b] VT merge undone', flush=True)\n"
    "else:\n"
    "    print('[exp100b] no submission_before_vt.csv: nothing undone', flush=True)\n")
pos = nb['cells'].index(code[agree[0]]) + 1
nb['cells'].insert(pos, {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': cell})
(HERE / 'run100_novt.ipynb').write_text(json.dumps(nb), encoding='utf-8')
print('inserted at', pos)
