# casmi26-align-train-inputs-1014 — DreaMS aligner training inputs

Private internal reference dataset (REF license line). Assembled IN PLACE ON
SID 2026-10-13 per the chemqvec handoff 2026-10-13, for the training kernel
n10705013/casmi26-align-train-star-1014 (dataset_sources). Kernel
requirements quoted: "attach the seal to train-inputs-1014 ONLY";
required_new = queries pair, mol_vectors trio, forbid_ids.txt;
config/align/dreams_armV_star.yaml "STRICTLY from" this dataset;
train_index.parquet preferred from this dataset (copy-preferred rglob).

## Contents

| file | what | sid source |
|---|---|---|
| queries_dreams.parquet (+ .meta.json) | align-queries, kept train 1305831 / val 145423 / test 3739, k_neg 127, ppm 5.0 | chemqvec/outputs/align_20261013/dreams/ (598775226 B) |
| mol_vectors.npy / .ids.txt / .meta.json | mol-vectors dim 768 = 6x128 blocks [S0 STAR E_1..E_4], float32, rows 725567 | chemqvec/outputs/align_20261013/emb/ (2228941952 B) |
| forbid_ids.txt | 40723 lines, sha256 5f2dfc96bf9034f3bc146821c9b646450ce1603cb63d25c0262b29c34eb94d3a | chemqvec/outputs/align_20261013/ |
| dreams.npy / dreams.ids.txt / dreams.meta.json | sealed step-7 DreaMS slot: dim 1024, float16, rows 2539608; shas = kernel SEALED_SHA256 2b1dc092… / ea8e967e… / c78d3e13…, npy size 5201117312 (== SEALED_NPY_BYTES); CONVERT-SKIPPED-SEALED path | align-train-1014/emb/ (DCONV_DONE sentinel 2026-10-13T17:17:50Z) |
| train_index.parquet | 56493635 B CV index (positional row i -> train.parquet; guards need inchikey14) | kaggle_CASMI2026/data/processed/ |
| config/align/dreams_armV_star.yaml | canonical arm config (749 B), git blob at c650a4f (vendor tree of chemqvec 111ac397) | vendor tree |
| SHA256SUMS | sha256 + bytes + relpath for every entry above + this README | generated on sid |

DreaMS shard set (dreams_emb_rg_rg00..20.f16.npy) is intentionally NOT
shipped: with the sealed trio in play the kernel skips CONVERT entirely
("not needed — sealed step-7 slot in play", kernel.py resolve_inputs).
reader_train_ids.txt is kernel-optional and absent from the sid owner dir.

## Provenance (verbatim from the shipped .meta.json files)

- Producer code_commit `111ac3973aca0f259cad32b69682a8da4970359b`
  (branch `explore/type-token-reader`, github.com/ideaconsult/chemqvec),
  rdkit `2026.03.3`, key recipe `casmi-ik14-tautomer-canonical-v2`
  (== scorer recipe `casmi-scorer-ik14-nostereo-tautomer-v1`).
- DreaMS embeddings commit `dbec3a0b514a99e5056cfccde4559fda8cfe8129`
  (https://github.com/pluskal-lab/DreaMS.git), msml
  `d35b34b0caee38348098cda852bff30d8b25cd25`; installed 2026-10-05 into
  .venv-dreams py3.11.16 on sid.

## Integrity

Every file sha256-verified ON SID before upload (verify_stage1014.py):
sealed trio vs kernel SEALED_SHA256 (parsed live from
`git show c650a4f:.../kernel.py`), big files vs the sid-side sha256sum
manifest (~/align1014_sha.txt, SHA_DONE), forbid sha also matches the
queries-meta inputs_sha256 stamp. Remote listing re-verified after create.
