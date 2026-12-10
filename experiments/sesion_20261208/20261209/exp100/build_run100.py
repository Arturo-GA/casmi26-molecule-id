"""EXP100: RunPod replay notebook = exp98/run607.ipynb (forced 607-panel rerun of the 0.531 stack, cosmorin's Iter17 cell
where the 0.532 notebook has it, then the layers orchestrator) with two changes:
  1. the Iter17 cell also dumps its fusion inputs (12 score columns, jn4 cache, top-25, valid masks) to
     /kaggle/working/neon17_dump.pkl, so F-3 (an extra 13th column) can be recomputed offline with the same weights;
     nothing else in the cell changes (the dump sits in a try/except and only reads local variables);
  2. the orchestrator runs only the two submitted layers (arm1 = FRNet protected head + Exp19 tail; tail_only),
     byte-identical to the cells in the submitted kernels (sha da808d0404c2 / 95e6988e3250).
Outputs in /kaggle/working: submission_pre_neon17.csv (0.531), submission_base0531.csv (= 0.532 here, after Iter17),
submission_arm1.csv, submission_tail_only.csv, neon17_dump.pkl, audits."""
import ast, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
nb = json.loads((ROOT / 'exp98/run607.ipynb').read_text(encoding='utf-8'))
code = [c for c in nb['cells'] if c['cell_type'] == 'code']
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']

it17 = (ROOT / 'exp98/iter17_cell.py').read_text(encoding='utf-8')
k = [i for i, c in enumerate(code) if src(c) == it17]
assert len(k) == 1, k
anchor = '    new_preds: List[str] = []\n'
assert it17.count(anchor) == 1
dump = (
    "    try:  # EXP100 instrumentation: dump the fusion inputs (read-only)\n"
    "        import pickle as _x100\n"
    "        if str(work_dir) == '/kaggle/working':\n"
    "            _x100.dump(dict(model_scores=model_scores, norm_w=norm_w, model_names=model_names,\n"
    "                            active=sorted(active_set), top25={m: list(all_cands_by_mid[m][:25]) for m in active_set},\n"
    "                            valid={m: fp_by_mol[m][1] for m in active_set},\n"
    "                            jn4={kk: {m: (jn4_src.get(kk) or {}).get(m) for m in active_set} for kk, _ in jn4_weights},\n"
    "                            jn4_weights=jn4_weights, alpha_jn=alpha_jn, w_log=w_log, rrf_alpha=rrf_alpha,\n"
    "                            audit=dict(audit)), open(Path(work_dir) / 'neon17_dump.pkl', 'wb'))\n"
    "            print('[exp100] neon17 dump written', len(active_set), flush=True)\n"
    "    except Exception as _e100:\n"
    "        print('[exp100] dump failed', repr(_e100)[:300], flush=True)\n")
code[k[0]]['source'] = it17.replace(anchor, dump + anchor)

orc = [i for i, c in enumerate(code) if '_LAYER_SRC = ' in src(c)]
assert len(orc) == 1
s = src(code[orc[0]])
a = s.find('_LAYER_SRC = ')
b = s.find('\n', a)
layers = ast.literal_eval(s[a + 13:b])
keep = {n: layers[n] for n in ('arm1', 'tail_only')}
sha = {n: hashlib.sha256(v[0].encode()).hexdigest()[:12] for n, v in keep.items()}
assert sha == {'arm1': 'da808d0404c2', 'tail_only': '95e6988e3250'}, sha
code[orc[0]]['source'] = s[:a] + '_LAYER_SRC = ' + repr(keep) + s[b:]
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None
(HERE / 'run100.ipynb').write_text(json.dumps(nb), encoding='utf-8')
print('ok', len(code), sha)
