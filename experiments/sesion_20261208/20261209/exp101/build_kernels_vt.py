"""EXP101 V: kernels = 59637501 (arm1: 0.532 + FRNet protected + Exp19 tail, with STRAT, no popularity prior) with a
stronger virtual NP tier (VT) merge rule. The VT cell's code is stored as an lzma/b85 blob with a sha256 check, so the
rule is overridden by a small cell inserted right before it (VT_RULE is read from globals when the overlay runs).
Base rule: {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}.
Lesson behind it: removing VT cost -0.049 on the public LB while the panels said +0.025, so the LB judges VT."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}
VARIANTS = {
    'vt_c05': (dict(BASE, c=0.5, c1=1.0), 'casmi26-0532-vt-c05'),
    'vt_fill12': (dict(BASE, fill=[3, 12]), 'casmi26-0532-vt-fill12'),
    'vt_k2': (dict(BASE, kmax=2), 'casmi26-0532-vt-k2'),
    'vt_all': ({k: v for k, v in BASE.items() if k != 'strat'}, 'casmi26-0532-vt-all'),
    'vt_c05_all': ({k: v for k, v in dict(BASE, c=0.5, c1=1.0).items() if k != 'strat'}, 'casmi26-0532-vt-c05-all'),
    # VT on every molecule, midpoint thresholds
    'vt_c075_all': ({k: v for k, v in dict(BASE, c=0.75, c1=1.25).items() if k != 'strat'}, 'casmi26-0532-vt-c075-all'),
    # Q-3: VT on every molecule + the tier author's transform / parent-count prior (vt_core defaults W_TF 0.25, W_NP 0.6;
    # the 0.532 config sets both to 0). logodds[t] = how often transform t's products are themselves known structures.
    'vt_all_tf': ({k: v for k, v in BASE.items() if k != 'strat'}, 'casmi26-0532-vt-all-tf', {'W_TF': 0.25, 'W_NP': 0.6}),
}
CFG_OLD = "'W_TF': 0, 'W_NP': 0,"
d = ROOT / 'exp98/kernels/arm1'
meta0 = json.loads((d / 'kernel-metadata.json').read_text())
txt = lambda c: c['source'] if isinstance(c['source'], str) else ''.join(c['source'])  # noqa: E731
for name in (sys.argv[1:] or VARIANTS):
    rule, slug, *cfg = VARIANTS[name]
    cfg = cfg[0] if cfg else {}
    cfg_new = f"'W_TF': {cfg.get('W_TF', 0)}, 'W_NP': {cfg.get('W_NP', 0)},"
    nb = json.loads((d / meta0['code_file']).read_text(encoding='utf-8'))
    idx = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and 'v66ag_source_cell_31' in txt(c)]
    assert len(idx) == 1, idx
    # the blob defines VT_RULE itself, then runs the overlay: patch the definition inside the exec'd body instead
    cell = txt(nb['cells'][idx[0]])
    old = "exec(compile(_v66ag_body, 'v66ag_source_cell_31', 'exec'), globals())"
    assert cell.count(old) == 1
    base_line = "VT_RULE = " + repr(BASE).replace("'notrestpos'", "'notrestpos'")
    new = ("_v66ag_src = _v66ag_body.decode('utf-8')\n"
           f"_v66ag_old = {repr('VT_RULE = ' + repr(BASE))}\n"
           "assert _v66ag_src.count(_v66ag_old) == 1, 'VT_RULE line not found'\n"
           f"_v66ag_src = _v66ag_src.replace(_v66ag_old, {repr('VT_RULE = ' + repr(rule))})\n"
           + (f"assert _v66ag_src.count({CFG_OLD!r}) == 1, 'VT_CFG W_TF/W_NP not found'\n"
              f"_v66ag_src = _v66ag_src.replace({CFG_OLD!r}, {cfg_new!r})\n" if cfg else "") +
           f"print('EXP101 VT rule override:', {repr(repr(rule))}, {repr(cfg_new if cfg else '')}, flush=True)\n"
           "exec(compile(_v66ag_src, 'v66ag_source_cell_31', 'exec'), globals())")
    nb['cells'][idx[0]]['source'] = cell.replace(old, new)
    out = HERE / 'kernels' / name
    out.mkdir(parents=True, exist_ok=True)
    fn = slug + '.ipynb'
    (out / fn).write_text(json.dumps(nb), encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(meta0, id='jarturo/' + slug, title=slug, code_file=fn), indent=2))
    print(name, idx[0], rule)
