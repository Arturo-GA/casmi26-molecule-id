# 🥈 Silver Medal · Kaggle Enveda CASMI 2026 — Molecule ID from Mass Spectra

Our solution and full research log for the Kaggle competition
[Enveda CASMI 2026 — Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

**Result: silver medal, 261st of 7,424 on the private leaderboard (MRR@25 0.385, up 770 places from public 0.532).**
Both final submissions (A and B) scored 0.385 on private.

Given the MS/MS spectra of an unknown molecule, the task is to submit up to 25 candidate
structures (SMILES) in order. The score is MRR@25 on the first 14 characters of the InChIKey
(2D connectivity): rank 1 is worth 1.0, rank 2 is 0.5, rank 25 is 0.04.

## Start here

| | |
|---|---|
| **Write-up** | [writeup/WRITEUP.md](writeup/WRITEUP.md) — what the final notebook does, what the swap was worth on public vs private, and how the two finals were picked |
| **Final notebook (A)** | [casmi26-0532-iter17-frnet-exp19tail](https://www.kaggle.com/code/jarturo/casmi26-0532-iter17-frnet-exp19tail) on Kaggle (public) |
| **Notebook header** | [writeup/notebook_header.md](writeup/notebook_header.md) — what is ours and what is not, with full credits |
| **December research** | [research/diciembre_2026/](research/diciembre_2026/) — 140+ rounds of protocols and analyses before the deadline; summaries in [RESUMEN_INVESTIGACION_20261213.md](research/diciembre_2026/RESUMEN_INVESTIGACION_20261213.md) and [INDICE_PRIORIDADES_20261212.md](research/diciembre_2026/INDICE_PRIORIDADES_20261212.md) |
| **Experiment history** | [docs/HISTORIAL_EXPERIMENTOS.md](docs/HISTORIAL_EXPERIMENTOS.md) — every hypothesis tested from October to December, with controls, metrics and why it was kept or dropped |

## Short version

We ran the popular public stack (sanpier's 0.531 notebook plus cosmorin's iter17 at 0.532) and
appended a guarded rank-1 swap taken unchanged from an older public notebook by yangxiao1999,
plus a tail of candidates matched against ISDB-LOTUS in-silico spectra and ranked by ICEBERG.
We trained nothing new for the final.

- The public leaderboard scored the swap +0.000. Our local panel said +0.017. Private said +0.015.
- Without the swap our notebook scores 0.370 on private; most of the 0.385 is the public stack's work.
- Every experiment got a written protocol (question, data, metric, pass/fail criterion) before it ran,
  and a small public gain was not enough to keep a change. That is what let us keep a change the
  public leaderboard scored as zero.

![Pipeline of final A](writeup/fig0_pipeline.png)

## Repository layout

| Folder | Contents |
|---|---|
| `writeup/` | Final write-up (English), the text pasted into Kaggle, notebook header and figures |
| `research/diciembre_2026/` | December research rounds (Spanish), analysis scripts and helper tools (`herramientas/`: submission validation, divergence between submissions) |
| `research/` | Audits of public notebooks, NIST rules research (`nist_update/`), reviews from October and November |
| `experiments/` | One folder per experiment (E1–E11, R1–R78 and later): `PROTOCOL.txt` written before running, code, contract checks, results. Bookkeeping in `experiments/STATUS.txt` |
| `submissions/` | Kaggle notebooks and build scripts as submitted, with ledgers and receipts |
| `docs/` | Competition rules, strategy, validation design, architecture reviews, schedules; [docs/research/](docs/research/) is the NIST-focused literature review |
| `kaggle/`, `tests/` | The first CPU retrieval pipeline (public 0.230) and its tests |
| `datasets/` | Metadata of our own Kaggle datasets (wheels are not versioned) |
| `tools/` | Experiment runner, Kaggle shortcuts, git hooks |

Most internal notes are in Spanish. Large weights, caches and competition data are not in the
repository: download the data from the competition page into `data/`.
The previous Spanish README is kept at [docs/README_HISTORICO.md](docs/README_HISTORICO.md).

## Credits

The final notebook is mostly other people's public work, and we are grateful to them:

- Public stack: [sanpier's 0.531 notebook](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap)
  and [cosmorin's iter17 reproduction](https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction),
  built on work by jnliang, yunlong and ozertuu.
- The rank-1 swap's scoring function and coefficients come from
  [yangxiao1999's notebook](https://www.kaggle.com/code/yangxiao1999/casmi26-p495-np-fusion-head-1119),
  running on taeyangg4's FRNet weights and dmitriigluzdov's natural-product table.
- ICEBERG weights trained on MassSpecGym, and ISDB-LOTUS in-silico spectra (Allard, Bisson and Rutz, CC BY 4.0).
- Enveda for hosting the competition.

Third-party public notebooks under `research/` were downloaded for auditing and keep their
original authors' licenses. Nothing here was trained on NIST data; the stack drops the rows
labelled NIST from its external library.
