"""EXP87: one local notebook = .531 private replay on a blind panel + the four submission layers.

Cells: the private replay notebook (forces IS_RERUN on the panel), then one orchestrator cell that
saves the base submission and, for each layer, restores it, executes that layer's extra cell(s)
(taken verbatim from the submitted notebooks: cells absent from the original .531), and stores
submission_<layer>.csv plus any receipt. A failing layer is logged and skipped.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'baseline/kaggle_v1/casmi26-lb-0-531-neural-rank-1-swap.ipynb'
LAYERS = {
    'frnet': ROOT / 'exp53/competition_candidate/kernel/casmi26-exp53-frnet-native.ipynb',
    'exp64': ROOT / 'exp64/competition_candidate/kernel/casmi26-exp64-native-frnet-ice-tail.ipynb',
    'arm1': ROOT / 'exp84/kernel/casmi26-0531-frnet-exp19tail.ipynb',
    'tail_only': ROOT / 'exp19/tail_only/kernel_tail_only/casmi26-0531-exp19-tail-only.ipynb',
}


def cells(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))['cells']


def main(replay_nb, out_nb):
    base_src = {''.join(c['source']) for c in cells(BASE)}
    nb = json.loads(Path(replay_nb).read_text(encoding='utf-8'))
    extra = {}
    for name, p in LAYERS.items():
        ex = [''.join(c['source']) for c in cells(p) if c['cell_type'] == 'code' and ''.join(c['source']) not in base_src]
        extra[name] = ex
        print(name, 'extra cells', len(ex), [len(s) for s in ex])
    orch = r'''
import json as _j, shutil as _sh, traceback as _tb, glob as _g, os as _os
from pathlib import Path as _P
_W = _P('/kaggle/working')
_sh.copy(_W / 'submission.csv', _W / 'submission_base0531.csv')
_LAYER_SRC = %s
_layer_log = {}
for _name, _srcs in _LAYER_SRC.items():
    _sh.copy(_W / 'submission_base0531.csv', _W / 'submission.csv')
    _before = set(_os.listdir(_W))
    try:
        for _s in _srcs:
            exec(compile(_s, 'layer_' + _name, 'exec'), globals())
        _sh.copy(_W / 'submission.csv', _W / ('submission_%%s.csv' %% _name))
        _layer_log[_name] = 'ok'
    except BaseException as _e:
        _layer_log[_name] = 'FAIL ' + repr(_e)[:500]
        _tb.print_exc()
    _new = sorted(set(_os.listdir(_W)) - _before)
    _d = _W / ('layer_' + _name); _d.mkdir(exist_ok=True)
    for _f in _new:
        if _f.endswith('.json') and (_W / _f).is_file():
            _sh.copy(_W / _f, _d / _f)
    print('LAYER', _name, _layer_log[_name], flush=True)
_sh.copy(_W / 'submission_base0531.csv', _W / 'submission.csv')
(_W / 'layers_log.json').write_text(_j.dumps(_layer_log, indent=1))
print(_layer_log)
''' % json.dumps(extra)
    nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                        'source': orch.splitlines(keepends=True)})
    Path(out_nb).write_text(json.dumps(nb), encoding='utf-8')
    print('written', out_nb, len(nb['cells']))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
