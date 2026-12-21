# CrossSarc: Cross-Script Sarcasm Detection in Native and Roman Urdu

Code, configurations and result files for the paper

> **Does Script Matter? Cross-Script Transfer and a Dual-Encoder Architecture for Sarcasm Detection in Native and Roman Urdu.**
> Wahab Khan *et al.* (under review).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
<!-- Replace XXXXXXX with the DOI Zenodo assigns after the first GitHub release. -->

## Overview

Prior Urdu sarcasm detection work evaluates models on Perso-Arabic text only. This repository supports a study that asks whether script matters. It contains:

* **CrossSarc**: two XLM-R encoders (one per script) joined by bidirectional cross-attention, trained with cross-entropy (label smoothing), supervised contrastive and consistency losses (`src/crosssarc/`).
* A command-line training script (`scripts/train_crosssarc.py`) for the single headline run and the three-seed check.
* The original Kaggle and Colab notebooks that produced the reported CrossSarc numbers (`notebooks/`).
* Result files: CrossSarc metrics, mBERT E1 per-example predictions and training history, and every results table of the paper as CSV (`results/`).

## Experimental conditions

| Condition | Train | Test |
|---|---|---|
| E1 | Native Urdu | Native Urdu |
| E2 | Roman Urdu | Roman Urdu |
| E3 | Native Urdu | Roman Urdu (zero-shot) |
| E4 | Roman Urdu | Native Urdu (zero-shot) |
| E5 | Concatenated | Concatenated |
| E6 | CrossSarc (both scripts, separate encoders) | |

Baselines: mBERT, MuRIL, XLM-R, XLM-T. See `baselines/README.md`.

## Main results (test set, F1)

| Model | E1 | E2 | E3 | E4 | E5 | E6 |
|---|---|---|---|---|---|---|
| mBERT | 0.8307 | 0.8202 | 0.3711 | 0.7351 | 0.8366 | – |
| MuRIL | 0.8481 | 0.8301 | 0.6813 | 0.8105 | 0.8480 | – |
| XLM-R | 0.8477 | 0.8298 | 0.7600 | 0.8042 | 0.8404 | – |
| XLM-T | 0.8469 | 0.8288 | 0.6733 | 0.7891 | 0.8464 | – |
| CrossSarc | – | – | – | – | – | 0.8467 |

CrossSarc (seed 42) reaches ROC-AUC 0.9047, the highest of all models. A three-seed run gives F1 0.8125 ± 0.0076; see `results/crosssarc_multiseed/` and the notes below.

## Installation

```bash
git clone https://github.com/<your-username>/CrossSarc.git
cd CrossSarc
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended (the original runs used an NVIDIA Tesla P100 on Kaggle and a Tesla T4 on Colab).

## Data

The dataset is **not** included in this repository. See [`data/README.md`](data/README.md) for how to obtain `SarcasmDT.csv` and the expected column format.

## Reproducing CrossSarc

```bash
# Headline single run (Table 16): seed 42, 10-epoch budget, early-stopping patience 3
python scripts/train_crosssarc.py --data data/SarcasmDT.csv --seeds 42 --epochs 10

# Three-seed robustness check (Section 9)
python scripts/train_crosssarc.py --data data/SarcasmDT.csv --seeds 42 43 44 --epochs 6
```

Each run writes `config.json`, `history.csv`, `metrics.csv`, `predictions.csv` and `best_model.pt` under `outputs/CrossSarc/E6_seed<seed>/`.

## Repository layout

```
src/crosssarc/      model, losses, data pipeline, metrics, training loop
scripts/            command-line entry point
notebooks/          original notebooks used for the reported runs (outputs kept)
baselines/          notes on the E1–E5 baseline runs
results/            metrics, predictions, histories and paper tables (CSV)
data/               data instructions (no data files)
docs/               release / Zenodo instructions
```

## Notes on provenance

* `notebooks/crosssarc_E6_headline_kaggle.ipynb` produced the E6 headline numbers (seed 42, Kaggle P100). Its configuration uses an epoch budget of 10 with early-stopping patience 3.
* `notebooks/crosssarc_multiseed_colab.ipynb` produced the three-seed results (Colab T4, epoch budget 6). Its log shows it was run on a different copy of the data file (16,430 raw rows, 1,281 test tweets) from the headline run (19,975 raw rows, 1,946 test tweets). The multi-seed figures are therefore **not** on the same test set as Table 16.
* The CrossSarc code in `src/` removes the notebooks' synthetic-data fallback: a missing data file now raises an error.

## Citation

If you use this code, please cite the paper and this software release (see `CITATION.cff`).

## License

Code: MIT (see `LICENSE`). Result files and documentation: CC BY 4.0. The underlying tweets remain subject to the original dataset's terms and to X/Twitter's terms of service.
