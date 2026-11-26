"""E4 (cumplimiento de los candidatos a final): consulta de SOLO LECTURA a la API de Kaggle.

Uso (desde la raiz del repo):
    .venv\\Scripts\\python.exe -I -X utf8 experiments\\compliance_finals_20261126\\query_sources.py
    .venv\\Scripts\\python.exe -I -X utf8 experiments\\compliance_finals_20261126\\query_sources.py --meta OTRO\\kernel-metadata.json

Que hace, solo con lecturas en proceso del SDK oficial (kaggle 2.2.x / kagglesdk):
  - cada dataset de `dataset_sources` (mas el control negativo heliosli/casmi26-frigid-e1, que Kaggle rechazo
    el 24-nov como "non-versioned"): get_dataset (version actual, fecha, licencia, privado, tamano, historial de
    versiones, descripcion), get_dataset_status y list_dataset_files (nombres y tamanos; NO descarga archivos);
  - cada kernel de `kernel_sources` (mas nuestro kernel de la pila vigente): list_kernels (version actual, ultima
    ejecucion, fuentes de datos) y list_kernel_session_output (solo nombres y tamanos de las salidas);
  - la competencia: list_competitions(search) para las fechas.
No escribe nada en Kaggle, no descarga archivos ni codigo, no lee ni imprime credenciales ni cabeceras (no usar
VERBOSE). Los errores HTTP se guardan solo con su codigo y los primeros 300 caracteres del cuerpo.

Salida: results/api_snapshot_<UTC>.json (crudo, una entrada por fuente) y results/api_snapshot.json (copia de la
ultima), mas un resumen por pantalla. build_matrix.py lee results/api_snapshot.json.
"""
import argparse
import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_META = ROOT / 'submissions' / 'hr_exactmass_0495' / 'kernel_v_0509_gen_fix3' / 'kernel-metadata.json'
CONTROL_DATASETS = ['heliosli/casmi26-frigid-e1']          # rechazado por Kaggle el 24-nov: "non-versioned datasets"
# Fuentes aguas arriba (no montadas por el kernel) que documentan la receta de pesos/intermedios que si se montan:
# componentes copiados dentro de dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets y entrenadores publicos.
UPSTREAM_DATASETS = [
    'megayak/casmi26-simulated-ranker-rows',        # sim_rank_rows_nofp.npz + par FPNet (copiados en v4g)
    'prvsiyan/casmi26-ranker-features',             # rank_train.npz (copiado en v4g)
    'prvsiyan/casmi26-fp-models-v2',                # FPNet del motor 2 (copiado en v4g)
    'ahmedberatozer/casmi26-training-code',         # codigo de entrenamiento publicado el 19-oct para el motor 1
    'ahmedberatozer/casmi26-fpnet-full1',
    'ahmedberatozer/casmi26-v4b-models',
    'ahmedberatozer/casmi26-v3-models',
    'ahmedberatozer/casmi26-v2-pool',
    'hengck23/hengck23-dreams-enveda-casmi26',
]
UPSTREAM_KERNELS = [
    'bgunshui/casmi26-scorer-train-public',         # entrenador de scorer-v2 y x1full; el 4-nov dejo de poder adjuntarse
    'ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products',   # la base 0,509 (celda VT)
    'taeyangg4/casmi26-lb-0-495-network-fr-p5-tail',
    'megayak/casmi26-two-rankers-one-engine',
    'dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures',
]
CODE_EXT = ('.py', '.ipynb', '.sh', '.r', '.md', '.txt', '.yaml', '.yml', '.toml', '.cfg')
WEIGHT_EXT = ('.pt', '.pth', '.ckpt', '.pkl', '.pickle', '.joblib', '.bin', '.safetensors', '.onnx', '.h5', '.lgb',
              '.model', '.cbm', '.json.gz')
TRAIN_HINTS = ('train', 'recipe', 'fit', 'make_', 'build', 'derive', 'prepare', 'export', 'config', 'readme',
               'license', 'notice', 'manifest', 'attribution', 'requirements')


def to_plain(obj):
    """kagglesdk object -> dict/list/str, tolerant to SDK versions."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [to_plain(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    for attr in ('to_dict',):
        fn = getattr(type(obj), attr, None)
        if fn is not None:
            try:
                return to_plain(fn(obj))
            except TypeError:
                try:
                    return to_plain(getattr(obj, attr)())
                except Exception:
                    pass
            except Exception:
                pass
    props = [p for p in dir(type(obj)) if not p.startswith('_') and isinstance(getattr(type(obj), p, None), property)]
    if props:
        out = {}
        for p in props:
            try:
                out[p] = to_plain(getattr(obj, p))
            except Exception as e:                     # noqa: BLE001
                out[p] = f'<error {type(e).__name__}>'
        return out
    name = getattr(obj, 'name', None)                # enums
    return name if isinstance(name, str) else str(obj)


def g(d, *keys):
    """Primer campo presente: to_dict del SDK usa camelCase y omite los valores por defecto (p. ej. isPrivate=False)."""
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d.get(k)
    return None


def http_error(e):
    resp = getattr(e, 'response', None)
    code = getattr(resp, 'status_code', None)
    body = ''
    try:
        body = (resp.text or '')[:300] if resp is not None else ''
    except Exception:                                 # noqa: BLE001
        body = ''
    return {'error': type(e).__name__, 'status_code': code, 'body_head': body, 'message': str(e)[:300]}


def classify_files(files):
    names = [f.get('name') or '' for f in files]
    low = [n.lower() for n in names]
    code = [n for n, l in zip(names, low) if l.endswith(CODE_EXT)]
    weights = [n for n, l in zip(names, low) if l.endswith(WEIGHT_EXT)]
    hints = [n for n, l in zip(names, low) if any(h in l.rsplit('/', 1)[-1] for h in TRAIN_HINTS)]
    ext = {}
    for l in low:
        e = l.rsplit('.', 1)[-1] if '.' in l.rsplit('/', 1)[-1] else '(sin extension)'
        ext[e] = ext.get(e, 0) + 1
    return {'n_files': len(names), 'ext_counts': dict(sorted(ext.items(), key=lambda kv: -kv[1])),
            'code_files': code[:80], 'weight_files': weights[:80], 'recipe_hint_files': hints[:80]}


def get_dataset(api, kaggle, ref):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    owner, slug = ref.split('/', 1)
    rec = {'ref': ref, 'kind': 'dataset', 'queried_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        req = ApiGetDatasetRequest()
        req.owner_slug, req.dataset_slug = owner, slug
        ds = kaggle.datasets.dataset_api_client.get_dataset(req)
        d = to_plain(ds)
        d.pop('files', None)                          # se listan aparte, paginados
        rec['dataset'] = d
    except Exception as e:                            # noqa: BLE001
        rec['dataset_error'] = http_error(e)
    # get_dataset_status devolvio 404 para todas las fuentes en la primera corrida (26-nov 01:55 UTC): no se usa.
    files, token, pages = [], None, 0
    try:
        while True:
            resp = api.dataset_list_files(ref, page_token=token, page_size=200)
            pages += 1
            batch = getattr(resp, 'dataset_files', None) or getattr(resp, 'files', None) or []
            for f in batch:
                files.append({'name': getattr(f, 'name', None), 'total_bytes': getattr(f, 'total_bytes', None),
                              'creation_date': to_plain(getattr(f, 'creation_date', None))})
            token = getattr(resp, 'next_page_token', None) or None
            if not token or pages >= 30:
                break
            time.sleep(0.3)
        rec['files'] = files
        rec['files_pages'] = pages
        rec['files_summary'] = classify_files(files)
    except Exception as e:                            # noqa: BLE001
        rec['files_error'] = http_error(e)
        rec['files'] = files
    return rec


def get_kernel(api, kaggle, ref, own=False):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    owner, slug = ref.split('/', 1)
    rec = {'ref': ref, 'kind': 'kernel', 'queried_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        if own:                                       # privado: solo aparece en la vista propia
            res = api.kernels_list(mine=True, search=slug, page_size=50)
        else:
            res = api.kernels_list(user=owner, search=slug, page_size=50)
        res = getattr(res, 'kernels', res)
        items = [to_plain(k) for k in (res or [])]
        exact = [k for k in items if str(k.get('ref', '')).lower() == ref.lower()]
        rec['kernel'] = exact[0] if exact else None
        rec['kernel_search_refs'] = [k.get('ref') for k in items][:20]
    except Exception as e:                            # noqa: BLE001
        rec['kernel_error'] = http_error(e)
    files, token, pages = [], None, 0
    try:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug = owner, slug
            req.page_size = 200
            if token:
                req.page_token = token
            resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
            pages += 1
            for f in (getattr(resp, 'files', None) or []):
                files.append({'name': getattr(f, 'file_name', None) or getattr(f, 'name', None),
                              'total_bytes': getattr(f, 'size', None) or getattr(f, 'total_bytes', None)})
            token = getattr(resp, 'next_page_token', None) or None
            if not token or pages >= 10:
                break
        rec['output_files'] = files
        rec['output_summary'] = classify_files(files)
    except Exception as e:                            # noqa: BLE001
        rec['output_error'] = http_error(e)
    return rec


def get_competition(api, ref):
    rec = {'ref': ref, 'kind': 'competition', 'queried_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        res = api.competitions_list(search='enveda')
        items = getattr(res, 'competitions', None) or res or []
        items = [to_plain(c) for c in items]
        hit = [c for c in items if ref.lower() in str(c.get('ref', '')).lower() or ref.lower() in str(c.get('url', '')).lower()]
        rec['competition'] = hit[0] if hit else None
        rec['search_refs'] = [c.get('ref') for c in items][:10]
    except Exception as e:                            # noqa: BLE001
        rec['competition_error'] = http_error(e)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta', default=str(DEFAULT_META))
    ap.add_argument('--out-dir', default=str(HERE / 'results'))
    ap.add_argument('--no-upstream', action='store_true', help='no consultar las fuentes aguas arriba')
    a = ap.parse_args()
    meta_path = Path(a.meta)
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()                                # lee la configuracion local; no se imprime nada de ella

    datasets = list(meta.get('dataset_sources', [])) + [c for c in CONTROL_DATASETS if c not in meta.get('dataset_sources', [])]
    kernels = list(meta.get('kernel_sources', [])) + [meta['id']]
    comps = list(meta.get('competition_sources', []))

    snap = {'kernel_metadata': str(meta_path.relative_to(ROOT)) if meta_path.is_relative_to(ROOT) else str(meta_path),
            'kernel_id': meta.get('id'), 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'controls': CONTROL_DATASETS, 'sources': []}
    with api.build_kaggle_client() as kaggle:
        for ref in datasets:
            rec = get_dataset(api, kaggle, ref)
            rec['role_in_meta'] = 'control' if ref in CONTROL_DATASETS and ref not in meta.get('dataset_sources', []) else 'dataset_source'
            snap['sources'].append(rec)
            time.sleep(0.4)
        for ref in kernels:
            rec = get_kernel(api, kaggle, ref, own=(ref == meta.get('id')))
            rec['role_in_meta'] = 'kernel_source' if ref in meta.get('kernel_sources', []) else 'own_kernel'
            snap['sources'].append(rec)
            time.sleep(0.4)
        if not a.no_upstream:
            for ref in UPSTREAM_DATASETS:
                rec = get_dataset(api, kaggle, ref)
                rec['role_in_meta'] = 'upstream'
                snap['sources'].append(rec)
                time.sleep(0.4)
            for ref in UPSTREAM_KERNELS:
                rec = get_kernel(api, kaggle, ref)
                rec['role_in_meta'] = 'upstream'
                snap['sources'].append(rec)
                time.sleep(0.4)
    for ref in comps:
        rec = get_competition(api, ref)
        rec['role_in_meta'] = 'competition_source'
        snap['sources'].append(rec)
    snap['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()

    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = out_dir / f'api_snapshot_{stamp}.json'
    out.write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding='utf-8')
    shutil.copyfile(out, out_dir / 'api_snapshot.json')

    print(f'{"fuente":62s} {"rol":14s} {"ver":>4s} {"nver":>4s} {"actualizado":20s} {"licencia":28s} {"GB":>7s} {"arch":>5s} cod pesos')
    for r in snap['sources']:
        if r['kind'] == 'dataset':
            d = r.get('dataset') or {}
            fs = r.get('files_summary') or {}
            gb = sum((f.get('total_bytes') or 0) for f in r.get('files', [])) / 1e9
            err = ' ERROR ' + str((r.get('dataset_error') or {}).get('status_code')) if r.get('dataset_error') else ''
            print(f'{r["ref"]:62s} {r["role_in_meta"]:14s} {str(g(d, "currentVersionNumber", "current_version_number")):>4s} '
                  f'{len(d.get("versions") or []):4d} {str(g(d, "lastUpdated", "last_updated"))[:19]:20s} '
                  f'{str(g(d, "licenseName", "license_name"))[:28]:28s} {gb:7.2f} {fs.get("n_files", 0):5d} '
                  f'{len(fs.get("code_files", [])):3d} {len(fs.get("weight_files", [])):5d}{err}')
        elif r['kind'] == 'kernel':
            k = r.get('kernel') or {}
            err = ' ERROR ' + str((r.get('kernel_error') or {}).get('status_code')) if r.get('kernel_error') else ''
            seen = 'visible' if k else 'NO LISTADO'
            print(f'{r["ref"]:62s} {r["role_in_meta"]:14s} {"":>4s} {"":>4s} {str(g(k, "lastRunTime", "last_run_time"))[:19]:20s} '
                  f'{"(kernel " + seen + ")":28s} {"":7s} {len(r.get("output_files", [])):5d}{err}')
        else:
            c = r.get('competition') or {}
            print(f'{r["ref"]:62s} deadline {c.get("deadline")} | error {r.get("competition_error")}')
    print('snapshot:', out.relative_to(ROOT))


if __name__ == '__main__':
    sys.exit(main())
