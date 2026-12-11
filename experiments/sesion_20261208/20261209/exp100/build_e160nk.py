"""EXP101 P-10b: the 0.532 without VT and STRAT (pod2/run100_novt.ipynb) with e160's FUSE_KEEP1 turned off: the 6P
fusion reranks all 25 (rank 1 included) with the same base prior 1/(i+1) and the same models/weights. The library
shield and everything else are untouched. Output: pod3/run100_e160nk.ipynb."""
import base64, json, re, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / 'pod2/run100_novt.ipynb').read_text(encoding='utf-8'))
t = lambda c: c['source'] if isinstance(c['source'], str) else ''.join(c['source'])  # noqa: E731
idx = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and '_E160_CELL35_Z = ' in t(c)]
assert len(idx) == 1, idx
s = t(nb['cells'][idx[0]])
z = re.search(r"_E160_CELL35_Z = '([^']+)'", s).group(1)
src = zlib.decompress(base64.b64decode(z)).decode('utf-8')
old = """            if len(_top25) > 2:
                _rest = _top25[1:]
                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)
                _reord = [_top25[0]] + [_rest[i] for i in _order]
                assert _reord[0] == _top25[0]
"""
new = """            if len(_top25) > 2:   # EXP101 P-10b: FUSE_KEEP1 off (rank 1 fused with ranks 2-25)
                _order = _gl_fuse.rerank_multi(_top25, None, [1.0 / (i + 1) for i in range(len(_top25))], _fms, _sdicts, _lams, top_n=len(_top25), min_covered=2)
                _reord = [_top25[i] for i in _order]
"""
assert src.count(old) == 1
src = src.replace(old, new)
src = src.replace("'step6_keep1': True,", "'step6_keep1': False,")
z2 = base64.b64encode(zlib.compress(src.encode('utf-8'), 9)).decode('ascii')
nb['cells'][idx[0]]['source'] = s.replace(z, z2)
out = HERE / 'pod3'
out.mkdir(exist_ok=True)
(out / 'run100_e160nk.ipynb').write_text(json.dumps(nb), encoding='utf-8')
print('patched cell', idx[0])
