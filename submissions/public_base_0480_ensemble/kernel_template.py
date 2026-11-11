"""Base publica 0.480 Neural Ensemble sobre el TEST real, con el contexto de candidatas exportado.

GENERADO por build.py: no editar este archivo, editar kernel_template.py y volver a generar.

Qué corre y por qué asi: el notebook publico 0.480 difiere del 0.479 que ya esta fijado en nuestro
dataset de entrada SOLO en dos celdas de codigo (verificado: el blob congelado FROZEN_B64 y los
modulos runner.py, neural_scores.py y consensus.py son byte a byte identicos). Este kernel arranca
del 0.479 fijado por sha256, sustituye esas dos celdas por las del 0.480 comprobando el sha256 de
cada una, y ejecuta el resultado con la competencia real montada, de modo que escribe su
submission.csv para las 400 moleculas. No hace falta subir ningun dataset nuevo.

Lo que anade el 0.480: busca bajo /kaggle/input un segundo bundle de scorer (final_model.pt junto a
config_used.json, excluyendo el publico) y promedia los dos scorers neurales por molecula,
0.5*z(publico) + 0.5*z(nuestro). Ese segundo modelo se adjunta como salida del notebook publico
bgunshui/casmi26-scorer-train-public, que entrena el kit publico de sanpier solo sobre el
train.parquet oficial, con external_paths vacio y 80 epocas en vez de 16; sin NIST y sin datos
externos (fuente leida y archivada en research/review_20261103/alexchilton_0480/).
Si ese bundle no apareciera, el propio notebook conserva el publico y el resultado degrada al
0.479; por eso aqui se comprueba explicitamente que el promedio se aplico.

Unico parche nuestro sobre el notebook: volcar el contexto de candidatas junto a la exportacion de
evidencia que ya hace. No se cambia ningun peso, umbral ni orden. Las variantes se escriben pero no
se promueven. No entrena nada, no usa internet, no toca reservas, no envia a la competencia.
"""
import os
for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONHASHSEED'] = '0'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['NUMBA_CACHE_DIR'] = '/kaggle/working/pb480_numba'
import base64, hashlib, json, shutil, sys, time, traceback
from pathlib import Path

ROOT = Path('/kaggle/working')
START = time.time()
PUBLIC_SHA256 = '913f882eff939fe4d63021eb314155279e26a2f1734882545e3d9bcd089cc3e2'   # 0.479 fijado
SOURCE_0480_SHA256 = '__SOURCE_0480_SHA256__'                                        # 0.480 de referencia
PATCH = json.loads('''__PATCH_JSON__''')
CHART_CELLS = (6, 7, 19)          # indices del 0.479: solo graficos; R10 verifico que omitirlas no altera predicciones
COMP_CELL = 4                     # celda que resuelve COMP
MODULES_CELL = 10                 # celda que define MODULES
NEURAL_RRF_WEIGHT = 0.25
NEURAL_RRF_OFFSET = 3.0


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def find_payload():
    for cand in Path('/kaggle/input').rglob('public_0479.ipynb'):
        if sha(cand) == PUBLIC_SHA256:
            return cand
    raise RuntimeError('No se encontro public_0479.ipynb con el sha256 fijado')


def find_competition():
    for base in (Path('/kaggle/input'), Path('/kaggle/input/competitions')):
        if not base.exists():
            continue
        for d in base.iterdir():
            if (d / 'test.parquet').exists() and (d / 'sample_submission.csv').exists() and (d / 'train.parquet').exists():
                return d
    raise RuntimeError('Competencia no montada')


def patched_notebook(path):
    """0.479 fijado + las dos celdas del 0.480, cada una comprobada por sha256."""
    nb = json.loads(path.read_text(encoding='utf-8'))
    applied = []
    for key, spec in sorted(PATCH.items(), key=lambda kv: int(kv[0])):
        i = int(key)
        assert nb['cells'][i]['cell_type'] == 'code', i
        payload = base64.b64decode(spec['b64'])
        got = hashlib.sha256(payload).hexdigest()
        assert got == spec['sha256'], (i, got, spec['sha256'])
        before = hashlib.sha256(''.join(nb['cells'][i]['source']).encode('utf-8')).hexdigest()
        nb['cells'][i]['source'] = payload.decode('utf-8')
        applied.append(dict(cell=i, from_0480_cell=spec['from_0480_cell'], chars=spec['chars'],
                            sha256_before=before, sha256_after=got))
    return nb, applied


def patched_runner(original):
    """Unico parche nuestro: volcar el contexto de candidatas junto a la exportacion de evidencia."""
    needle = "    export(scope,root)"
    addition = """    export(scope,root)
    pools={}
    for mid in sorted(scope['te'].molecule_id.astype(str).unique()):
        values=list(scope['BASE'].get(mid,([],[],0.))[0])
        values+=list(scope.get('PREFUSION_LISTS',{}).get(mid,[]))
        values+=list(scope.get('ENG',{}).get(mid,{}).get('smiles',[]))
        values+=list(scope.get('PC',{}).get(mid,{}).get('pc',[]))
        pools[mid]=list(dict.fromkeys(values))[:500]
    (root/'candidate_context.json').write_text(json.dumps(pools))
"""
    assert original.count(needle) == 1, 'runner.py no tiene el punto de exportacion esperado'
    result = original.replace(needle, addition.rstrip())
    result = result.replace("source_adaptations=[]", "source_adaptations=['export label-free candidate context']")
    compile(result, 'patched_runner.py', 'exec')
    return result


def run_public_notebook(notebook, competition):
    scope = {'__name__': 'public_base_0480_ensemble'}
    adaptations = []
    stopped = None
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        if i in CHART_CELLS:
            continue
        source = ''.join(cell['source'])
        print('PB480 CELL', i, 'START', flush=True)
        try:
            exec(compile(source, f'public_0480_cell_{i}', 'exec'), scope)
        except SystemExit as exc:
            # El notebook sale asi en su modo rapido de muestra; no es un fallo.
            stopped = dict(cell=i, reason=str(exc))
            print('PB480 CELL', i, 'SystemExit:', str(exc)[:300], flush=True)
            break
        if i == COMP_CELL:
            seen = Path(str(scope['COMP']))
            assert (seen / 'test.parquet').exists() and (seen / 'sample_submission.csv').exists(), str(seen)
            if seen.resolve() != competition.resolve():
                print('PB480 AVISO: el notebook resolvio otra ruta de competencia', seen, 'vs', competition, flush=True)
            scope['display'] = lambda *a, **k: None
            scope['tiles'] = lambda *a, **k: None
            scope['note'] = lambda title, text, *a, **k: print('NOTE', title, str(text)[:300], flush=True)
        if i == MODULES_CELL:
            prior = scope['MODULES']['runner.py']
            modified = patched_runner(prior)
            scope['MODULES']['runner.py'] = modified
            scope['MODULE_SHA256']['runner.py'] = hashlib.sha256(modified.encode()).hexdigest()
            adaptations.append(dict(cell=i, change='candidate context export only',
                                    old_sha256=hashlib.sha256(prior.encode()).hexdigest(),
                                    new_sha256=scope['MODULE_SHA256']['runner.py']))
        print('PB480 CELL', i, 'DONE', round(time.time() - START, 1), flush=True)
    full = bool(scope.get('IS_RERUN'))
    flags = {f: bool(scope.get(f)) for f in ('IS_RERUN', 'PIPELINE_DONE', 'NEURAL_OK', 'CONSENSUS_OK')}
    if full and stopped is None:
        for flag, value in flags.items():
            assert value, 'Bandera del notebook en falso en corrida completa: ' + flag
    else:
        print('PB480 MODO MUESTRA o salida temprana:', json.dumps(flags), json.dumps(stopped), flush=True)
    return scope, adaptations, full, flags, stopped


def ensemble_evidence():
    """El promedio de los dos scorers solo ocurrio si aparecieron ambos artefactos."""
    bundle = ROOT / 'ours_bundle' / 'final_model.pt'
    ours = ROOT / 'neural_ours.parquet'
    public = ROOT / 'neural_public.parquet'
    out = dict(second_bundle_staged=bundle.exists(), neural_ours_written=ours.exists(),
               neural_public_written=public.exists())
    out['ensemble_applied'] = all(out.values())
    if bundle.exists():
        out['second_bundle_sha256'] = sha(bundle)
        out['second_bundle_bytes'] = bundle.stat().st_size
    return out


def validate(csv_path, sample):
    import pandas as pd
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert list(frame.columns) == ['molecule_id', 'smiles'], frame.columns.tolist()
    assert frame.molecule_id.is_unique and set(frame.molecule_id) == set(sample.molecule_id)
    assert len(frame) == len(sample)
    counts = []
    for mid, text in frame.itertuples(index=False):
        parts = [p for p in text.split(';') if p]
        assert text and len(parts) == len(text.split(';')), 'candidata vacia en ' + mid
        assert len(parts) <= 25 and len(set(parts)) == len(parts), 'duplicado exacto o >25 en ' + mid
        counts.append(len(parts))
    return dict(rows=len(frame), min_candidates=min(counts), median_candidates=sorted(counts)[len(counts) // 2],
                max_candidates=max(counts), sha256=sha(csv_path))


def write_variants(root, sample, metric_key_module):
    import numpy as np, pandas as pd
    sys.path.insert(0, str(metric_key_module.parent))
    from metric_key import metric_key
    report = {}
    base = pd.read_csv(root / 'base_stack.csv', dtype=str, keep_default_na=False)
    lists = {r.molecule_id: r.smiles.split(';') for r in base.itertuples(index=False)}
    pools = json.loads((root / 'candidate_context.json').read_text()) if (root / 'candidate_context.json').exists() else {}
    evidence = next(root.rglob('neural_candidate_features.parquet'), None)
    if evidence is not None:
        f = pd.read_parquet(evidence)
        rows = []
        for mid in base.molecule_id:
            g = f[f.molecule_id == mid].sort_values('baseline_rank', kind='stable')
            active = len(g) > 0 and bool(g.processed.iloc[0]) and bool(g.neural_ok.all()) \
                and np.isfinite(g.neural_score.to_numpy(float)).all()
            if not active:
                rows.append((mid, ';'.join(lists[mid])))
                continue
            n = len(g)
            baseline = np.arange(1, n + 1)
            nr = np.empty(n, int)
            nr[np.argsort(-g.neural_score.to_numpy(float), kind='stable')] = baseline
            fused = np.argsort(-(1 / (NEURAL_RRF_OFFSET + baseline) + NEURAL_RRF_WEIGHT / (NEURAL_RRF_OFFSET + nr)), kind='stable')
            smiles = g.smiles.iloc[fused].tolist()
            assert sorted(smiles) == sorted(g.smiles.tolist())
            rows.append((mid, ';'.join(smiles)))
        pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(root / 'variant_v1.csv', index=False)
        report['variant_v1'] = validate(root / 'variant_v1.csv', sample)
        report['variant_v1']['note'] = ('orden del congelado + RRF del scorer ENSAMBLADO con peso 0.25; '
                                        'no validada en el test, no promovida')
    else:
        report['variant_v1'] = dict(skipped='no se encontro neural_candidate_features.parquet')
    keys = {}
    if evidence is not None and 'metric_key' in f.columns:
        keys.update({s: k for s, k in zip(f.smiles, f.metric_key) if isinstance(k, str) and len(k) == 14})
    report['keys_from_notebook_export'] = len(keys)

    def key_of(smi):
        if smi not in keys:
            keys[smi] = metric_key(smi)
        return keys[smi]

    for name in ('base_stack', 'variant_v1'):
        src = root / f'{name}.csv'
        if not src.exists():
            continue
        frame = pd.read_csv(src, dtype=str, keep_default_na=False)
        rows = []; recovered = 0; touched = 0
        for mid, text in frame.itertuples(index=False):
            original = text.split(';')
            seen = set(); kept = []
            for s in original:
                k = key_of(s)
                if k is not None and k in seen:
                    continue
                if k is not None:
                    seen.add(k)
                kept.append(s)
            if len(kept) < len(original):
                touched += 1
                for s in pools.get(mid, []):
                    if len(kept) >= len(original):
                        break
                    k = key_of(s)
                    if s in kept or (k is not None and k in seen):
                        continue
                    kept.append(s)
                    if k is not None:
                        seen.add(k)
                    recovered += 1
            rows.append((mid, ';'.join(kept)))
        pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(root / f'{name}_keydedup.csv', index=False)
        report[f'{name}_keydedup'] = validate(root / f'{name}_keydedup.csv', sample)
        report[f'{name}_keydedup'].update(lists_with_duplicate_keys=touched, slots_refilled=recovered)
    return report


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    import pandas as pd
    pinned = find_payload()
    competition = find_competition()
    metric_key_module = next(p for p in Path('/kaggle/input').rglob('metric_key.py'))
    sample = pd.read_csv(competition / 'sample_submission.csv', dtype=str, keep_default_na=False)
    notebook, patch_applied = patched_notebook(pinned)
    identity = dict(experiment='PUBLIC-BASE-0480-ENSEMBLE', started_unix=START,
                    pinned_0479=str(pinned), pinned_0479_sha256=PUBLIC_SHA256,
                    reference_0480_sha256=SOURCE_0480_SHA256, patched_cells=patch_applied,
                    competition=str(competition), molecules=len(sample),
                    metric_key_sha256=sha(metric_key_module), kernel_sha256=sha(Path(__file__)),
                    second_scorer='bgunshui/casmi26-scorer-train-public (kit publico de sanpier, solo train.parquet oficial, external_paths vacio, 80 epocas)',
                    training=False, internet=False, reserves_touched=False)
    (ROOT / 'pb480_identity.json').write_text(json.dumps(identity, indent=2))
    print('PB480 IDENTITY', json.dumps(identity)[:2000], flush=True)
    try:
        scope, adaptations, full_run, flags, stopped = run_public_notebook(notebook, competition)
        checks = dict(notebook_flags=flags, full_run=full_run, early_exit=stopped,
                      ensemble=ensemble_evidence())
        assert (ROOT / 'submission.csv').exists(), 'El notebook no escribio submission.csv'
        shutil.copyfile(ROOT / 'submission.csv', ROOT / 'base_stack.csv')
        if full_run and stopped is None:
            checks['base_stack'] = validate(ROOT / 'base_stack.csv', sample)
            assert checks['ensemble']['ensemble_applied'], \
                'El segundo scorer no se aplico: esta corrida equivale al 0.479, no se debe enviar'
        else:
            rows = pd.read_csv(ROOT / 'base_stack.csv', dtype=str, keep_default_na=False)
            checks['base_stack'] = dict(sample_mode=True, rows=len(rows), sha256=sha(ROOT / 'base_stack.csv'),
                                        note='muestra del notebook: no se comprueban contratos ni se promueve nada')
        context = ROOT / 'candidate_context.json'
        if context.exists():
            pools = json.loads(context.read_text())
            sizes = sorted(len(v) for v in pools.values())
            checks['candidate_context'] = dict(molecules=len(pools), min=sizes[0] if sizes else 0,
                                               median=sizes[len(sizes) // 2] if sizes else 0,
                                               max=sizes[-1] if sizes else 0, sha256=sha(context))
        try:
            if full_run and stopped is None:
                checks.update(write_variants(ROOT, sample, metric_key_module))
            else:
                checks['variants'] = 'omitidas en modo muestra'
        except BaseException as exc:
            checks['variants_error'] = repr(exc)
            checks['variants_traceback'] = traceback.format_exc()
            print('PB480 AVISO: variantes no generadas:', repr(exc), flush=True)
        receipt = json.loads((ROOT / 'execution_receipt.json').read_text()) if (ROOT / 'execution_receipt.json').exists() else {}
        result = dict(status='COMPLETE' if (full_run and stopped is None) else 'COMPLETE_SAMPLE_MODE',
                      identity=identity, adaptations=adaptations, checks=checks, public_receipt=receipt,
                      elapsed_seconds=round(time.time() - START, 1),
                      final_submission='base_stack (lista publicada del notebook 0.480, sin promover variantes)')
        (ROOT / 'pb480_result.json').write_text(json.dumps(result, indent=2, default=str))
        print('PB480 COMPLETE', json.dumps(result, default=str)[:4000], flush=True)
    except BaseException as exc:
        (ROOT / 'pb480_error.json').write_text(json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2))
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
