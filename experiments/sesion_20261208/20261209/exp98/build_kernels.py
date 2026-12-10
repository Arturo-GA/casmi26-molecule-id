"""EXP98: Kaggle kernels = cosmorin's public 0.532 notebook (0.531 cells + Iter17 cell, byte-identical) + our layer
cells appended verbatim from the submitted arm-1 / tail-only notebooks (cells absent from the 0.531 base).
Variants: 'arm1' (FRNet protected head + Exp19 tail) and 'tail' (Exp19 tail only)."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
COS = ROOT / 'ext_cosmorin532/casmi26-0532-repro-iter17-keep1'
BASE = ROOT / 'baseline/kaggle_v1/casmi26-lb-0-531-neural-rank-1-swap.ipynb'
LAYERS = {'arm1': ROOT / 'exp84/kernel', 'tail': ROOT / 'exp19/tail_only/kernel_tail_only'}
SLUG = {'arm1': 'casmi26-0532-iter17-frnet-exp19tail', 'tail': 'casmi26-0532-iter17-exp19-tail-only'}


def pack(s):
    import base64, lzma
    blob = base64.b85encode(lzma.compress(s.encode('utf-8'), preset=9)).decode()
    sha = hashlib.sha256(s.encode('utf-8')).hexdigest()
    return ('# Cell stored losslessly (lzma+b85) to fit the 1 MB kernel-source limit; executed verbatim.\n'
            'import base64 as _pk_b64, lzma as _pk_lz, hashlib as _pk_h\n'
            f'_pk_src = _pk_lz.decompress(_pk_b64.b85decode({blob!r})).decode("utf-8")\n'
            f'assert _pk_h.sha256(_pk_src.encode("utf-8")).hexdigest() == {sha!r}\n'
            'exec(compile(_pk_src, "packed_cell", "exec"), globals())\n')


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


base_code = {src(c) for c in json.loads(BASE.read_bytes())['cells'] if c['cell_type'] == 'code'}
cmeta = json.loads((COS / 'kernel-metadata.json').read_bytes())
cnb = json.loads((COS / cmeta['code_file']).read_bytes())
for name, kdir in LAYERS.items():
    lmeta = json.loads((kdir / 'kernel-metadata.json').read_bytes())
    lnb = json.loads((kdir / lmeta['code_file']).read_bytes())
    lcode = [c for c in lnb['cells'] if c['cell_type'] == 'code']
    pos = [i for i, c in enumerate(lcode) if src(c) not in base_code]
    assert pos and pos == list(range(len(lcode) - len(pos), len(lcode))), (name, pos, len(lcode))  # extras are trailing
    extra = [lcode[i] for i in pos]
    nb = json.loads(json.dumps(cnb))
    nb['cells'] = nb['cells'] + [{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                                  'source': src(c)} for c in extra]
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
            s = src(c)
            if len(s) > 40000 and s not in base_code:  # Iter17 and our layer: stored losslessly (1 MB source limit)
                c['source'] = pack(s)
    out = HERE / 'kernels' / name
    out.mkdir(parents=True, exist_ok=True)
    fn = SLUG[name] + '.ipynb'
    (out / fn).write_text(json.dumps(nb), encoding='utf-8')
    ds = list(dict.fromkeys(cmeta['dataset_sources'] + lmeta['dataset_sources']))
    meta = dict(id='jarturo/' + SLUG[name], title=SLUG[name], code_file=fn, language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=['gpu'],
                dataset_sources=ds, competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                kernel_sources=list(dict.fromkeys(cmeta['kernel_sources'] + lmeta['kernel_sources'])),
                model_sources=[], docker_image=lmeta['docker_image'], machine_shape='NvidiaTeslaT4')
    assert cmeta['docker_image'] == lmeta['docker_image']
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(name, 'extra cells', len(extra), [len(src(c)) for c in extra], 'total cells', len(nb['cells']),
          'datasets', len(ds), hashlib.sha256((out / fn).read_bytes()).hexdigest()[:16])
