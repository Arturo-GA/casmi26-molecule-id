"""E00: clave de la metrica sobre todas las estructuras de train y sobre listas reales."""
import csv, json, os, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from metric_key import metric_key, metric_keys_chunk  # noqa: E402

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', Path(__file__).parent / 'results'))
OUT = Path(__file__).parent / 'results'
WORKERS = int(PARAMS.get('workers', 4))
LIMIT = PARAMS.get('limit')
CHUNK = 200
LISTS = {
    'control_0230': ROOT / 'submissions/small_group_e7/run_v1/submission_control.csv',
    'e7_0227': ROOT / 'submissions/small_group_e7/run_v1/submission.csv',
}


def load_structures():
    """smiles -> (inchikey14 de train, librerias de origen)."""
    pf = pq.ParquetFile(ROOT / 'data/train.parquet')
    key_of, libs = {}, defaultdict(set)
    for batch in pf.iter_batches(batch_size=200_000, columns=['normalized_smiles', 'inchikey14', 'ingest_lib']):
        for s, k, lib in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), batch.column(2).to_pylist()):
            key_of[s] = k
            libs[s].add(lib)
    return key_of, libs


def list_duplicates(path):
    freed, rows, unreadable, total = [], 0, 0, 0
    with open(path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            cands = [c for c in row['smiles'].split(';') if c]
            keys = [metric_key(c) for c in cands]
            unreadable += sum(k is None for k in keys)
            good = [k for k in keys if k is not None]
            freed.append(len(good) - len(set(good)))
            rows += 1
            total += len(cands)
    return {'lists': rows, 'candidates': total, 'unreadable': unreadable,
            'duplicate_slots_total': sum(freed), 'duplicate_slots_mean_per_list': round(sum(freed) / rows, 4),
            'lists_with_duplicates': sum(x > 0 for x in freed), 'max_duplicates_in_a_list': max(freed)}


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    key_of, libs = load_structures()
    smiles = sorted(key_of)
    if LIMIT:
        smiles = smiles[::max(1, len(smiles) // int(LIMIT))][:int(LIMIT)]
    print(f'estructuras unicas: {len(smiles)}  (lectura {time.time() - t0:.0f} s)', flush=True)

    chunks = [smiles[i:i + CHUNK] for i in range(0, len(smiles), CHUNK)]
    plain, metric = [], []
    t1 = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, res in enumerate(pool.map(metric_keys_chunk, chunks), 1):
            for p, m in res:
                plain.append(p)
                metric.append(m)
            if i % 100 == 0 or i == len(chunks):
                done = len(metric)
                rate = done / (time.time() - t1)
                print(f'{done}/{len(smiles)}  {rate:.0f}/s  restante {(len(smiles) - done) / rate / 60:.1f} min', flush=True)
    elapsed = time.time() - t1

    train = [key_of[s] for s in smiles]
    if not LIMIT:
        pq.write_table(pa.table({'normalized_smiles': smiles, 'inchikey14': train,
                                 'plain_key': plain, 'metric_key': metric}), OUT / 'metric_keys.parquet')

    n = len(smiles)
    failed = sum(m is None for m in metric)
    by_metric = defaultdict(set)
    for t, m in zip(train, metric):
        if m is not None:
            by_metric[m].add(t)
    merged_groups = {m: ks for m, ks in by_metric.items() if len(ks) > 1}
    lib_total, lib_diff = Counter(), Counter()
    for s, t, m in zip(smiles, train, metric):
        for lib in libs[s]:
            lib_total[lib] += 1
            lib_diff[lib] += (m is not None and m != t)
    n_train_keys = len(set(train))
    metrics = {
        'structures_unique_smiles': n,
        'train_inchikey14_unique': n_train_keys,
        'metric_key_unique': len(by_metric),
        'failed_to_key': failed,
        'failed_fraction': round(failed / n, 6),
        'plain_key_differs_from_train': sum(p is not None and p != t for p, t in zip(plain, train)),
        'metric_key_differs_from_train': sum(m is not None and m != t for m, t in zip(metric, train)),
        'metric_key_differs_from_train_fraction': round(sum(m is not None and m != t for m, t in zip(metric, train)) / n, 5),
        'tautomer_changes_key_fraction': round(sum(m is not None and p is not None and m != p for m, p in zip(metric, plain)) / n, 5),
        'train_keys_collapsed_by_metric_key': sum(len(k) for k in merged_groups.values()) - len(merged_groups),
        'train_keys_collapsed_fraction': round((sum(len(k) for k in merged_groups.values()) - len(merged_groups)) / n_train_keys, 5),
        'merged_groups': len(merged_groups),
        'largest_merged_group': max((len(k) for k in merged_groups.values()), default=1),
        'differs_fraction_by_library': {lib: round(lib_diff[lib] / lib_total[lib], 4) for lib in sorted(lib_total)},
        'keying_seconds': round(elapsed, 1),
        'keying_ms_per_structure_per_worker': round(1000 * elapsed * WORKERS / n, 2),
        'workers': WORKERS,
        'limit': LIMIT,
    }
    for name, path in LISTS.items():
        if path.is_file():
            metrics['lists_' + name] = list_duplicates(path)
    text = json.dumps(metrics, indent=2)
    (RUN_DIR / 'metrics.json').write_text(text, encoding='utf-8')
    if not LIMIT:
        (OUT / 'metrics.json').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
