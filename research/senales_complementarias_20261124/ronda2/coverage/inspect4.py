import pyarrow.parquet as pq
for f in [r"C:/Kaggle/CASMI 2026/experiments/frigid_bench_20261123/private/frigid_truth.parquet"]:
    try:
        t = pq.read_table(f).to_pandas(); print(f, t.shape); print(t.columns.tolist()); print(t.head(3)); print(t.group.value_counts() if 'group' in t else '')
    except Exception as e:
        print('ERR', f, e)
