# CASMI26: public 0.532 stack + guarded rank-1 swap + ISDB tail

Final submission A of our team in Enveda CASMI 2026 (submission `59637501`): **public 0.532, private 0.385**. The scored run is version 1 of this notebook. Later versions only replace the description cells, which in the scored version were still cosmorin's original text. No code cell was changed.

## What is ours and what is not

**Most of this notebook is not ours.** The first 41 code cells are cosmorin's public notebook [How to Reach Silver: CASMI26 0.532 Reproduction](https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction), which is sanpier's 0.531 notebook plus the Iter17 cell. We did not change their code. One of the 41 cells, the Iter17 cell, is stored compressed (lzma + base85) because our build script packs long cells to stay under Kaggle's 1 MB source limit. It runs verbatim and is checked against its SHA-256.

**What we appended is the last code cell**, also stored compressed. It runs after the stack has written its 25 candidates and does two things:

1. **Guarded rank-1 swap.** It runs the rank-1 head from the last cell of yangxiao1999's public notebook [`casmi26-p495-np-fusion-head-1119`](https://www.kaggle.com/code/yangxiao1999/casmi26-p495-np-fusion-head-1119): the function and its 17 published coefficients, unchanged, on taeyangg4's FRNet weights and dmitriigluzdov's natural-product knowledge table. One of the top 3 candidates takes rank 1 if its head score beats the leader's by 0.4. We added two guards: no swap when the leader matches a reference spectrum with similarity 0.8 or higher, and none when the stack has already replaced the leader. We trained nothing.
2. **Tail.** Candidates matched against ISDB-LOTUS in-silico spectra and ranked by ICEBERG simulations go into the last two or three ranks. The ranks above are not touched.

On the private leaderboard the swap was worth +0.015 (0.370 without it, 0.385 with it). The tail was worth 0.000.

## Credits

Lineage of the public stack, as listed in cosmorin's notebook:

| Stage | Author and notebook | Public LB |
|---|---|---|
| V66AG + 6-model KEEP1 isomer fusion + STRAT | `jnliang/casmi-e160-0524-strat-keep1-6p-h1n1` | 0.526 |
| Analog `TOP_NEIGHBOURS` 8 to 12 | `yunlong/casmi26-v111-v524-nb12` | 0.527 |
| Neural rank-1 swap | `ozertuu` / [`sanpier/casmi26-lb-0-531-neural-rank-1-swap`](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) | 0.531 |
| Iter17 fusion on ranks 2 to 25 | `cosmorin/casmi26-0531-iter17-r225-keep1` | 0.532 |

What the appended cell uses:

| Piece | Author | Source |
|---|---|---|
| Rank-1 head: function and coefficients, unchanged | yangxiao1999 | notebook `yangxiao1999/casmi26-p495-np-fusion-head-1119` |
| FRNet weights and scoring cell | taeyangg4 | dataset `taeyangg4/casmi26-fr3to25-clean` |
| Natural-product knowledge table | dmitriigluzdov | dataset `dmitriigluzdov/casmi26-natural-product-knowledge-table` |
| ISDB v5.0.0 LOTUS in-silico spectra | Pierre-Marie Allard, Jonathan Bisson, Adriano Rutz | https://doi.org/10.5281/zenodo.14887271 (CC BY 4.0) |
| ICEBERG, public MassSpecGym weights (`msg_all`) | Goldman et al., ms-pred | https://github.com/samgoldman97/ms-pred |

Thanks also to the authors of every dataset in the Input panel, and to Enveda for hosting.

## Data

- Every dataset attached by the public stack is a public Kaggle dataset by its author.
- Three attached datasets are ours. They are public, like every other input, so this notebook can be copied and re-run:
  - `jarturo/casmi26-isdb-lotus-v5-index`: ISDB v5.0.0 LOTUS (energySum), indexed by exact mass and polarity, with precursor peaks removed and square roots of intensities.
  - `jarturo/casmi26-exp19-complete-parent-profiles`: ICEBERG spectra for the tail's catalogue of candidate structures, computed offline with the public MassSpecGym weights.
  - `jarturo/casmi26-parent-sim`: used here only for the list of those structures and their masses.

  All three feed only the tail, which did not move the private score. The swap uses public inputs only.
- NIST: the stack drops the rows of its external spectral library whose source label contains "NIST" (`EXTLIB_NIST_CLEAN = True`, 117 rows in our runs of this stack). To our knowledge no model here was trained on NIST data. For third-party weights we rely on what their authors state.

## Reading the two compressed cells

```python
import base64, lzma
# BLOB is the string literal inside the cell
print(lzma.decompress(base64.b85decode(BLOB)).decode("utf-8"))
```
