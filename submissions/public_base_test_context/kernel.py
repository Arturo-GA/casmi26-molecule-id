"""Corre la base publica 0.479 fijada sobre el TEST real de la competencia y exporta su contexto.

Qué hace, y qué no:
  - Ejecuta el notebook publico `public_0479.ipynb` (sha256 fijado, el mismo que audito R10) con la
    competencia real montada, de modo que escribe su `submission.csv` para las 400 moleculas.
  - Parchea un unico modulo del notebook (`runner.py`) para volcar, ademas, el contexto de
    candidatas por molecula (BASE u PREFUSION u ENG u PC, deduplicado) y conserva la exportacion de
    evidencia por candidata que el propio notebook produce. Esos dos archivos son el sustrato que
    hoy no tenemos: la lista profunda y los rangos por motor sobre las moleculas reales del test.
  - Escribe variantes nombradas ademas de la lista publicada, sin elegir ninguna por su puntaje:
    `base_stack.csv` (lo que publica el notebook), `variant_v1.csv` (fusion RRF del scorer neural
    con peso 0.25 uniforme, que es la receta 0.466 y la mejor variante de capa en nuestro panel no
    expuesto de R10) y sus versiones con deduplicacion por clave de la metrica.
  - `submission.csv` queda siendo la lista publicada del notebook. Ninguna variante se promueve
    aqui; la eleccion es una decision aparte y documentada.
No entrena nada, no usa internet, no toca reservas, no envia a la competencia.
Escrito a mano (no generado). Autorizado por Arturo el 2026-11-03.
"""
import os
for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONHASHSEED'] = '0'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['NUMBA_CACHE_DIR'] = '/kaggle/working/pbtc_numba'
import hashlib, json, shutil, sys, time, traceback
from pathlib import Path

ROOT = Path('/kaggle/working')
START = time.time()
# El notebook publico que audito R10, byte a byte igual al de alexchilton (LB 0.479).
PUBLIC_SHA256 = '913f882eff939fe4d63021eb314155279e26a2f1734882545e3d9bcd089cc3e2'
CHART_CELLS = (6, 7, 19)          # solo graficos; R10 ya verifico que omitirlas no altera predicciones
NEURAL_RRF_WEIGHT = 0.25          # receta 0.466 del propio notebook (submission.py, weight=.25)
NEURAL_RRF_OFFSET = 3.0


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def find_payload():
    """El dataset privado de R10 ya contiene el notebook fijado y metric_key.py; no se sube nada nuevo."""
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


def patched_runner(original):
    """Unico parche al notebook: volcar el contexto de candidatas junto a la exportacion de evidencia."""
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


def run_public_notebook(notebook_path, competition):
    scope = {'__name__': 'public_base_test_context'}
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    adaptations = []
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        if i in CHART_CELLS:
            continue
        source = ''.join(cell['source'])
        print('PBTC PUBLIC CELL', i, 'START', flush=True)
        exec(compile(source, f'public_0479_cell_{i}', 'exec'), scope)
        if i == 4:
            seen = Path(str(scope['COMP']))
            assert (seen / 'test.parquet').exists() and (seen / 'sample_submission.csv').exists(), str(seen)
            if seen.resolve() != competition.resolve():
                print('PBTC AVISO: el notebook resolvio otra ruta de competencia', seen, 'vs', competition, flush=True)
            scope['display'] = lambda *a, **k: None
            scope['tiles'] = lambda *a, **k: None
            scope['note'] = lambda title, text, *a, **k: print('NOTE', title, str(text)[:300], flush=True)
        if i == 10:
            prior = scope['MODULES']['runner.py']
            modified = patched_runner(prior)
            scope['MODULES']['runner.py'] = modified
            scope['MODULE_SHA256']['runner.py'] = hashlib.sha256(modified.encode()).hexdigest()
            adaptations.append(dict(cell=i, change='candidate context export only',
                                    old_sha256=hashlib.sha256(prior.encode()).hexdigest(),
                                    new_sha256=scope['MODULE_SHA256']['runner.py']))
        print('PBTC PUBLIC CELL', i, 'DONE', round(time.time() - START, 1), flush=True)
    # El notebook publico procesa solo una muestra (12 moleculas) en una corrida normal y las 400
    # cuando Kaggle lo reejecuta al enviarlo. En muestra no se valida ni se promueve nada: se informa.
    full = bool(scope.get('IS_RERUN'))
    flags = {f: bool(scope.get(f)) for f in ('IS_RERUN', 'PIPELINE_DONE', 'NEURAL_OK', 'CONSENSUS_OK')}
    if full:
        for flag, value in flags.items():
            assert value, 'Bandera del notebook en falso en corrida completa: ' + flag
    else:
        print('PBTC MODO MUESTRA: IS_RERUN falso, no se valida el envio.', json.dumps(flags), flush=True)
    return scope, adaptations, full, flags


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
    """Variantes nombradas; ninguna se elige aqui por su puntaje."""
    import numpy as np, pandas as pd
    sys.path.insert(0, str(metric_key_module.parent))
    from metric_key import metric_key
    report = {}
    base = pd.read_csv(root / 'base_stack.csv', dtype=str, keep_default_na=False)
    lists = {r.molecule_id: r.smiles.split(';') for r in base.itertuples(index=False)}
    pools = json.loads((root / 'candidate_context.json').read_text()) if (root / 'candidate_context.json').exists() else {}

    # Variante V1: orden del congelado + fusion de rangos reciprocos del scorer neural, peso 0.25.
    evidence = next(root.rglob('neural_candidate_features.parquet'), None)
    if evidence is not None:
        f = pd.read_parquet(evidence)
        rows = []
        for mid in base.molecule_id:
            g = f[f.molecule_id == mid].sort_values('baseline_rank', kind='stable')
            # Misma condicion que submission.py del notebook: solo donde su propio scorer es valido.
            active = len(g) > 0 and bool(g.processed.iloc[0]) and bool(g.neural_ok.all()) \
                and np.isfinite(g.neural_score.to_numpy(float)).all()
            if not active:
                rows.append((mid, ';'.join(lists[mid])))
                continue
            n = len(g)
            baseline = np.arange(1, n + 1)
            order_neural = np.argsort(-g.neural_score.to_numpy(float), kind='stable')
            nr = np.empty(n, int)
            nr[order_neural] = baseline
            fused = np.argsort(-(1 / (NEURAL_RRF_OFFSET + baseline) + NEURAL_RRF_WEIGHT / (NEURAL_RRF_OFFSET + nr)), kind='stable')
            smiles = g.smiles.iloc[fused].tolist()
            assert sorted(smiles) == sorted(g.smiles.tolist())
            rows.append((mid, ';'.join(smiles)))
        pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(root / 'variant_v1.csv', index=False)
        report['variant_v1'] = validate(root / 'variant_v1.csv', sample)
        report['variant_v1']['changed_rows'] = int(sum(
            1 for mid, text in pd.read_csv(root / 'variant_v1.csv', dtype=str, keep_default_na=False).itertuples(index=False)
            if text.split(';') != lists[mid]))
        report['variant_v1']['weight'] = NEURAL_RRF_WEIGHT
        report['variant_v1']['note'] = 'receta 0.466 del propio notebook; mejor variante de capa en el panel no expuesto de R10, no validada en el test'
    else:
        report['variant_v1'] = dict(skipped='no se encontro neural_candidate_features.parquet')

    # Deduplicacion por clave de la metrica y relleno desde el contexto: un hueco repetido no aporta nada.
    # Para las 25 del notebook se usa la clave que el propio notebook exporto (su RDKit 2026.03.3);
    # solo las candidatas del contexto necesitan calcularla aqui.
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
            freed = len(original) - len(kept)
            if freed:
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
        report[f'{name}_keydedup'].update(lists_with_duplicate_keys=touched, slots_refilled=recovered,
                                          note='clave de la metrica = SMILES sin estereo -> tautomero canonico -> InChIKey14')
    return report


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    import pandas as pd
    notebook = find_payload()
    competition = find_competition()
    metric_key_module = next(p for p in Path('/kaggle/input').rglob('metric_key.py'))
    sample = pd.read_csv(competition / 'sample_submission.csv', dtype=str, keep_default_na=False)
    identity = dict(experiment='PUBLIC-BASE-TEST-CONTEXT', started_unix=START,
                    public_notebook=str(notebook), public_sha256=PUBLIC_SHA256,
                    competition=str(competition), molecules=len(sample),
                    metric_key_module=str(metric_key_module), metric_key_sha256=sha(metric_key_module),
                    kernel_sha256=sha(Path(__file__)), competition_submission_written=True,
                    training=False, internet=False, reserves_touched=False)
    (ROOT / 'pbtc_identity.json').write_text(json.dumps(identity, indent=2))
    print('PBTC IDENTITY', json.dumps(identity), flush=True)
    try:
        scope, adaptations, full_run, flags = run_public_notebook(notebook, competition)
        assert (ROOT / 'submission.csv').exists(), 'El notebook no escribio submission.csv'
        shutil.copyfile(ROOT / 'submission.csv', ROOT / 'base_stack.csv')
        checks = dict(notebook_flags=flags, full_run=full_run)
        if full_run:
            checks['base_stack'] = validate(ROOT / 'base_stack.csv', sample)
        else:
            import pandas as _pd
            rows = _pd.read_csv(ROOT / 'base_stack.csv', dtype=str, keep_default_na=False)
            checks['base_stack'] = dict(sample_mode=True, rows=len(rows), sha256=sha(ROOT / 'base_stack.csv'),
                                        note='muestra del notebook: no se comprueban contratos ni se promueve nada')
        context = ROOT / 'candidate_context.json'
        if context.exists():
            pools = json.loads(context.read_text())
            sizes = sorted(len(v) for v in pools.values())
            checks['candidate_context'] = dict(molecules=len(pools), min=sizes[0],
                                               median=sizes[len(sizes) // 2], max=sizes[-1], sha256=sha(context))
        # El post-proceso no puede costar la corrida de la base: submission.csv y las exportaciones
        # ya estan escritas en este punto. Un fallo aqui se registra y no aborta.
        try:
            if full_run:
                checks.update(write_variants(ROOT, sample, metric_key_module))
            else:
                checks['variants'] = 'omitidas en modo muestra'
        except BaseException as exc:
            checks['variants_error'] = repr(exc)
            checks['variants_traceback'] = traceback.format_exc()
            print('PBTC AVISO: variantes no generadas:', repr(exc), flush=True)
        receipt = json.loads((ROOT / 'execution_receipt.json').read_text()) if (ROOT / 'execution_receipt.json').exists() else {}
        result = dict(status='COMPLETE' if full_run else 'COMPLETE_SAMPLE_MODE', identity=identity,
                      adaptations=adaptations, checks=checks, public_receipt=receipt,
                      elapsed_seconds=round(time.time() - START, 1),
                      final_submission='base_stack (lista publicada del notebook, sin promover variantes)',
                      note=('corrida completa: submission.csv tiene las 400 moleculas' if full_run else
                            'modo muestra: Kaggle reejecuta el notebook al enviarlo y entonces procesa las 400'))
        (ROOT / 'pbtc_result.json').write_text(json.dumps(result, indent=2, default=str))
        print('PBTC COMPLETE', json.dumps(result, default=str)[:4000], flush=True)
    except BaseException as exc:
        (ROOT / 'pbtc_error.json').write_text(json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2))
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
