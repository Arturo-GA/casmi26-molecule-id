# Attribution of added folders (casmi26-attributed-v4g-reproduction-assets)

This version adds byte-identical copies of the public Kaggle datasets below, each in a folder named after its source dataset, so that one notebook can mount a single maintained dataset. The original authors own these files; their licences and notices apply and are not changed by this dataset. Cite the original datasets and the works they credit.

| Folder | Source dataset | Author | Licence | Files | Size (GB) |
|---|---|---|---|---:|---:|
| `casmi26-v4b-models/` | [casmi26-v4b-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models) | ahmedberatozer | other | 66 | 1.683 |
| `casmi26-v3-models/` | [casmi26-v3-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v3-models) | ahmedberatozer | other | 18 | 0.412 |
| `casmi26-v2-pool/` | [casmi26-v2-pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool) | ahmedberatozer | other | 7 | 1.685 |
| `casmi26-fpnet-full1/` | [casmi26-fpnet-full1](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-fpnet-full1) | ahmedberatozer | other | 1 | 0.199 |
| `casmi26-iceberg/` | [casmi26-iceberg](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg) | ahmedberatozer | other | 40 | 0.067 |
| `casmi26-glacier/` | [casmi26-glacier](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier) | ahmedberatozer | other | 39 | 0.061 |
| `casmi26-fp-models-v2/` | [CASMI26 fingerprint models (single + merged)](https://www.kaggle.com/datasets/prvsiyan/casmi26-fp-models-v2) | prvsiyan | CC-BY-NC-SA-4.0 | 2 | 0.288 |
| `casmi26-ranker-features/` | [CASMI26 candidate-ranker training features](https://www.kaggle.com/datasets/prvsiyan/casmi26-ranker-features) | prvsiyan | CC-BY-NC-SA-4.0 | 1 | 0.010 |
| `chebi-lipidmaps-casmi26/` | [ChEBI + LIPID MAPS candidates for CASMI26](https://www.kaggle.com/datasets/prvsiyan/chebi-lipidmaps-casmi26) | prvsiyan | CC-BY-NC-SA-4.0 | 3 | 0.060 |
| `coconut-casmi26-candidates/` | [COCONUT 2.0 candidates + fingerprints (CASMI26)](https://www.kaggle.com/datasets/prvsiyan/coconut-casmi26-candidates) | prvsiyan | CC-BY-NC-SA-4.0 | 4 | 0.423 |
| `casmi26-simulated-ranker-rows/` | [CASMI26 Simulated Ranker Rows](https://www.kaggle.com/datasets/megayak/casmi26-simulated-ranker-rows) | megayak | CC0-1.0 | 6 | 0.366 |
| `hengck23-dreams-enveda-casmi26/` | [hengck23-dreams-enveda-casmi26](https://www.kaggle.com/datasets/hengck23/hengck23-dreams-enveda-casmi26) | hengck23 | MIT | 9 | 6.861 |
| `rdkit-2026-3-3-wheel/` | [rdkit 2026.3.3 wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel) | metric | unknown | 4 | 0.149 |
| `rdkit-wheels/` | [rdkit wheels](https://www.kaggle.com/datasets/eveliaveldrine/rdkit-wheels) | eveliaveldrine | apache-2.0 | 3 | 0.060 |
| `casmi-chebi-lmsd-structures/` | [ChEBI + LIPID MAPS structures (CASMI 2026)](https://www.kaggle.com/datasets/sergiomalv/casmi-chebi-lmsd-structures) | sergiomalv | CC-BY-4.0 | 6 | 0.106 |
| `casmi26-pubchemlite-cc0-candidate-fingerprints/` | [CASMI26 PubChemLite CC0 Candidate Fingerprints](https://www.kaggle.com/datasets/franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints) | franciscoangulo | CC0-1.0 | 4 | 0.361 |

## Licence notes

- **CC-BY-NC-SA-4.0**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0; adaptations must keep this licence.
- **CC-BY-4.0**: Creative Commons Attribution 4.0 (ChEBI and LIPID MAPS sources, as stated by the source dataset).
- **CC0-1.0**: Public-domain dedication (CC0 1.0).
- **MIT**: MIT licence of the source dataset (DreaMS-derived resource).
- **apache-2.0**: Apache License 2.0 (RDKit wheels repackaged by the source author).
- **other**: The source card states: use under the respective source licences (non-commercial, with attribution); the competition training data include CC BY-NC components and COCONUT is CC BY 4.0. See the LICENSE-NOTICE/README files inside the folder where present.
- **unknown**: RDKit is distributed under the BSD 3-Clause licence; wheel published by the competition metric account.

Copied on 2026-10-13 from the latest public versions. Files existing in earlier versions of this dataset are unchanged.

The folder `casmi-chebi-lmsd-structures/` was added on 2026-10-16 (byte-identical copy of the source dataset).

The folder `casmi26-pubchemlite-cc0-candidate-fingerprints/` was added on 2026-10-18 (byte-identical copy of the source dataset: 6,930-bit fingerprints, masses and metadata of 385,760 PubChemLite candidates absent from COCONUT, derived by the source from cosmicbe/casmi26-pubchemlite; PubChemLite: Schymanski et al., J. Cheminform. 13, 19 (2021)).

The folder `casmi26-spec2mol/` was added on 2026-10-27. It is not a copy: it holds a spectrum–structure model trained by the author of this dataset on the competition training file (weights `spec2mol.pt`, architecture `spec2mol_model.py`, spectrum features `spec2mol_features.py`), following the idea of Saner Turhaner's neural re-ordering (https://www.kaggle.com/code/sanpier/pubchem-neural025-lb-0-466). Licence CC-BY-NC-SA-4.0; the competition data terms apply.
