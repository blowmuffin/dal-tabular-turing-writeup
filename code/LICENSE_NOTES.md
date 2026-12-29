# Models and libraries: version, release date, licence, source

Release dates of packages are the upload dates on PyPI (`https://pypi.org/project/<name>/<version>/`), read on 2026-12-26. The rule of the competition for pretrained models: open source or publicly available, released before 2026-12-14.

## Pretrained models in the submitted files

| Model | Version and file | SHA-256 | Released | Licence | Source | Used for |
|---|---|---|---|---|---|---|
| TabICLv2, classifier | `tabicl-classifier-v2-20260212.ckpt` | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` | uploaded 2026-02-12; we pin revision `4dcd344ece2c00be9e831fdd35bed57b5ad83e19` of 2026-02-18, which only changed the README | BSD-3-Clause | Hugging Face `jingang/TabICL` | first scoring, model N, in-context features, start of our fine-tuning |
| TabICLv2, regressor | `tabicl-regressor-v2-20260212.ckpt` | `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` | the same | BSD-3-Clause | the same | numeric columns of the in-context features |
| Our weights, fine-tuned from the classifier | `ft_g0.ckpt` | `2b6e0a3a52b6c2ec8d84a8777702dea039914449bd0642eb77f41b2a60959400` | made by us 2026-12-23 | base BSD-3-Clause; [TO FILL: licence we give; proposal in `LICENSE_PROPOSAL.txt`, the user decides] | [TO FILL: public address] | models V and W, tables with odd numbers |
| the same | `ft_g1.ckpt` | `39848bb1a3fb5790dd630fdde156e4f92ceae62dccbd3f01d299214ed396c6c5` | made by us 2026-12-23 | the same | the same | models V and W, tables with even numbers |

Dates, licence and both hashes of TabICLv2 were read again from Hugging Face on 2026-12-26 and agree. `src/base_model.py` stops a run that loads another file.

The fine-tuned weights are our own training on copies that we generated from the competition files (`WRITEUP.md`, section 3). They are not a public model that we took over. We read the rule as allowing this; the organizers have not been asked. [TO FILL: their answer, if asked.]

**Tried, in no submitted file:** LimiX-2 (released 2026-09-15, non-commercial licence; the organizers allow models with such licences, forum topic 770627, 2026-12-20), NVIDIA Kumo Tabular (released 2026-09-28, OpenMDW 1.1) and Mitra-v2 (`autogluon/mitra-classifier-2`, weights of 2026-09-03, Apache-2.0; run only on the laptop, its code is not in this folder). No code of the route downloads LimiX-2: the option for it was cut out of `kernels/gen2_kernel/make.py`. The text of `weights_as_run/ft_run.py`, kept exactly as it ran, still holds it; it was switched off in that run.

## Libraries, CPU steps (`requirements/cpu.txt`; the notebooks install exactly these)

| Library | Version | Released | Licence |
|---|---|---|---|
| Python | 3.13 | | PSF-2.0 |
| numpy | 2.5.5 | 2026-11-15 | BSD-3-Clause (parts 0BSD, MIT, Zlib, CC0-1.0) |
| pandas | 3.1.2 | 2026-11-30 | BSD-3-Clause |
| scikit-learn | 1.10.0 | 2026-12-09 | BSD-3-Clause |
| scipy | 1.18.1 | 2026-08-21 | BSD-3-Clause |
| lightgbm | 4.7.0 | 2026-07-18 | MIT |
| pyarrow | 26.0.1 | 2026-11-03 | Apache-2.0 |
| joblib | 1.6.0 | 2026-08-31 | BSD-3-Clause |
| threadpoolctl | 3.8.0 | 2026-11-05 | BSD-3-Clause |
| python-dateutil | 4.0.0 | 2026-11-01 | BSD-3-Clause |
| tzdata | 2026.6 | 2026-10-28 | Apache-2.0 |
| six | 1.17.0 | 2024-12-04 | MIT |

`cpu.txt` is the full list of our environment. It also names catboost, xgboost (both Apache-2.0), matplotlib, plotly and others; the route does not import them.

## Libraries, GPU notebooks (`requirements/kaggle_gpu.txt`)

| Library | Version | Released | Licence | Installed by |
|---|---|---|---|---|
| torch | 2.11.0+cu130 | 2026-03-23 | BSD-3-Clause | Kaggle image |
| tabicl | 2.2.1 | 2026-12-04 | BSD-3-Clause | the notebook, pinned |
| numpy | 2.1.3 | 2024-11-02 | BSD-3-Clause | Kaggle image |
| pandas | 2.3.3 | 2025-09-29 | BSD-3-Clause | Kaggle image |
| scikit-learn | 1.6.1 | 2025-01-10 | BSD-3-Clause | Kaggle image |
| lightgbm | 4.6.0 | 2025-02-15 | MIT | Kaggle image |

joblib, scipy, huggingface_hub (Apache-2.0) and the other packages that these need also come with the image; the logs do not print their versions.

## Laptop environments

Models V of `c14` and all models of the repaired tables of `c14` were computed on a laptop (RTX 4050, Windows) with torch 2.14.1+cu130 and tabicl 2.2.1: `requirements/gpu_laptop_tabicl.txt`, `gpu_laptop_neural.txt`. The route in `README.md` computes them on Kaggle instead. All packages in both lists that the code imports have the licences named above.

## Our own code

Everything in `src/`, `kernels/`, `run/`, `check/` and `finders/` is our own. The generators' copies are own implementations of published methods (rank swapping, SMOTE, CART, TVAE, Gaussian diffusion, latent classes, marginal trees); no code of a synthetic-data library was taken over. The task sampler for the fine-tuning uses the module `_finetune/data.py` of `tabicl`. [TO FILL: licence of our code; proposal in `LICENSE_PROPOSAL.txt`, the user decides. By the competition's rules (Foundational Rules, 6b) code that is shared counts as licensed under an OSI-approved licence that does not limit commercial use, and it must be shared on Kaggle, in the forum or the notebooks of the competition.]
