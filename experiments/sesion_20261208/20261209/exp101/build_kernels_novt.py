"""EXP101b kernels: the two submitted EXP101 kernels (59681180 nostrat, 59681173 nostrat_prior) + the VT-undo cell
right after the VT x analog agree cell (same cell as the RunPod replay exp100/run100_novt.ipynb, measured there on
the 607 panel queries: +0.025 / +0.010 / +0.036 MRR on 294 / NP-250 / 63 over the 0.532, 0 firsts lost)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
cell = json.loads((ROOT / 'exp100/run100_novt.ipynb').read_text(encoding='utf-8'))
undo = [c for c in cell['cells'] if c['cell_type'] == 'code' and '# EXP100b: undo the virtual NP tier' in
        (c['source'] if isinstance(c['source'], str) else ''.join(c['source']))]
assert len(undo) == 1
SRC = {'novt_nostrat': ('nostrat', 'casmi26-0532-novt-nostrat-frnet-tail'),
       'novt_nostrat_prior': ('nostrat_prior', 'casmi26-0532-novt-nostrat-prior-frnet-tail')}
for name, (src, slug) in SRC.items():
    d = HERE / 'kernels' / src
    meta0 = json.loads((d / 'kernel-metadata.json').read_text())
    nb = json.loads((d / meta0['code_file']).read_text(encoding='utf-8'))
    txt = lambda c: c['source'] if isinstance(c['source'], str) else ''.join(c['source'])  # noqa: E731
    idx = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and '# ===== VT x ANALOG AGREEMENT (own work) =====' in txt(c)]
    assert len(idx) == 1, idx
    nxt = txt(nb['cells'][idx[0] + 1])
    assert 'submission_pre_overlay.csv' in nxt, nxt[:200]   # the snapshot cell must follow, as in the replay
    nb['cells'].insert(idx[0] + 1, json.loads(json.dumps(undo[0])))
    out = HERE / 'kernels' / name
    out.mkdir(parents=True, exist_ok=True)
    fn = slug + '.ipynb'
    (out / fn).write_text(json.dumps(nb), encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(meta0, id='jarturo/' + slug, title=slug, code_file=fn), indent=2))
    print(name, idx[0] + 1, (out / fn).stat().st_size)
