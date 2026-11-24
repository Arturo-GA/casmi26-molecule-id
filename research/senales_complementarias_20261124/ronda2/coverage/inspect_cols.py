import sys, pyarrow.parquet as pq
base = r"C:/Kaggle/CASMI 2026/experiments/r10b_external_np_0501/outputs/raw0501_runpod_l40s_fp16_empty_pool_v2/"
for f in ["final_candidate_evidence.parquet", "neural_candidate_features.parquet"]:
    t = pq.ParquetFile(base + f)
    print(f, t.metadata.num_rows)
    print("  ", t.schema_arrow.names)
for f in [r"C:/Kaggle/CASMI 2026/experiments/r10b_external_np_0501/cache/candidates.parquet", r"C:/Kaggle/CASMI 2026/experiments/r10b_external_np_0501/panel/inference/queries.parquet"]:
    t = pq.ParquetFile(f)
    print(f, t.metadata.num_rows)
    print("  ", t.schema_arrow.names[:60])
