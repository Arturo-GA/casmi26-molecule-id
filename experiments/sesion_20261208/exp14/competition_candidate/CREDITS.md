# Exp14 VT50 rescoring with MIST MSG-aug

- MIST pretrained model by Hongxuan Liu, DOI 10.5281/zenodo.23303289, MIT. This package uses the official `mist_msg_aug.ckpt` with MassSpecGym and synthetic augmentation. [Zenodo record and license](https://zenodo.org/records/23303289)
- MIST inference source from the Coley Group repository at revision `48e339be6535546c87ba4f6b81a0f787c2e4ac40`, MIT. Upstream MIT and the retained ms-pred notice are in the source archive. [Pinned MIST source](https://github.com/coleygroup/MIST/tree/48e339be6535546c87ba4f6b81a0f787c2e4ac40)
- Goldman, Wohlwend, Stražar, Haroush, Xavier and Coley, “Annotating metabolite mass spectra with domain-inspired chemical formula transformers”, Nature Machine Intelligence (2023). [Paper](https://doi.org/10.1038/s42256-023-00708-3)
- MassSpecGym by Bushuiev et al. [Training dataset](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym)
- h5py 3.16.0 by the h5py maintainers, BSD-3-Clause, provided as the original CPython 3.13 Linux wheel with its bundled notices. [PyPI release](https://pypi.org/project/h5py/3.16.0/)
- Base and virtual candidate tier by the contributors to sanpier's version 1. The private candidate preserves the original notebook cells and source attachments. [CASMI base](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap)
