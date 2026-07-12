# ActiveFusion

Repository for **ActiveFusion: Fused representations improve active learning for molecular property prediction**.

This code runs active learning experiments for molecular property prediction using fixed molecular representations, pretrained foundation model representations, graph neural network representations, and fused representation pairs.

## Environment

```bash
conda env create -f environment.yml
conda activate GNN
```


## Repository Layout

```text
acquisition/      Acquisition functions for active learning
data_tools/       Dataset loading, scaffold/random splitting, and representations
model/            Active learning, surrogate models, and GNN training pipelines
script/           Main experiment and utility scripts
utils/            Shared helpers for metrics, seeding, and graph construction
visual/           Plotting and analysis scripts
data/             Local data files
```


## Data

For MoleculeNet-style benchmarks, the code uses `torch_geometric.datasets.MoleculeNet` and writes downloaded data under `./data/MoleculeNet` by default. Typical dataset names include `ESOL`, `FreeSolv`, and `Lipo`.

The `permeability` dataset is included in `data/` as pre-split CSV files:


These files are used automatically when `--dataset permeability` is selected. The expected columns are `Smiles` and `MTB Standardized Residuals`.

## Usage

Basic active learning run with a Gaussian Process surrogate, ECFP representation, expected improvement acquisition, and scaffold splitting:

```bash
python -m script.train \
  --dataset ESOL \
  --repr_1 ecfp \
  --model_type gp \
  --uq EI \
  --repeats 10 \
  --seed 42 \
  --init_train_size 200 \
  --iteration 15 \
  --batch_size 50 \
  --split_mode scaffold
```

Example fused-representation run:

```bash
python -m script.train \
  --dataset Lipo \
  --repr_1 Chemprop \
  --repr_2 rdkit \
  --model_type gp \
  --uq EI \
  --repeats 10 \
  --seed 42 \
  --init_train_size 200 \
  --iteration 15 \
  --batch_size 50 \
  --split_mode scaffold
```

Example GNN-based representation run:

```bash
python -m script.train \
  --dataset FreeSolv \
  --repr_1 Chemprop \
  --model_type gp \
  --uq EI \
  --repeats 10 \
  --seed 42 \
  --init_train_size 200 \
  --iteration 15 \
  --batch_size 50 \
  --split_mode scaffold
```

Example fine-tuned foundation-model run (`molformer_ft` / `chemberta_ft`).
These representations supervise-fine-tune the encoder on the current labeled set
at every active learning round, then re-embed the pool with the updated encoder
before the GP acquisition step:

```bash
python -m script.train \
  --dataset FreeSolv \
  --repr_1 molformer_ft \
  --model_type gp \
  --uq EI \
  --repeats 3 \
  --seed 42 \
  --init_train_size 80 \
  --iteration 10 \
  --batch_size 28 \
  --split_mode scaffold
```

Swap `--repr_1 molformer_ft` for `chemberta_ft` to fine-tune ChemBERTa instead,
or use `molformer` / `chemberta` (without `_ft`) for the frozen-encoder variants.

## Main Options

- `--dataset`: dataset name. Examples: `ESOL`, `FreeSolv`, `Lipo`, `AqSolDB`, `permeability`.
- `--repr_1`, `--repr_2`: molecular representations. Supported fixed/pretrained representations include `ecfp`, `rdkit`, `unimol`, `chemberta`, and `molformer`; the fine-tuned foundation-model variants `chemberta_ft` and `molformer_ft` re-fine-tune the encoder each active learning round (single representation only, no `--repr_2`); GNN representations include `Chemprop` and `AttentiveFP`.
- `--model_type`: surrogate model, either `gp` or `rf`.
- `--uq`: acquisition strategy. Common options include `random`, `greedy`, `UCB`, `EI`, `PI`, `entropy`, `novelty_uncertainty_addition`, `novelty_variance_reduction`, `variance_reduction_novelty`, and `novelty_uncertainty_filter`. Use `None` or omit this argument for a non-active-learning baseline.
- `--split_mode`: `scaffold` or `random`.
- `--repeats`: number of repeated runs.
- `--init_train_size`: initial labeled pool size.
- `--iteration`: number of active learning rounds.
- `--batch_size`: number of molecules acquired per round.
- `--gnn_train_round` / `--no-gnn_train_round`: retrain the GNN encoder from scratch during each active learning round instead of pretraining once per repeat. Enabled by default; pass `--no-gnn_train_round` to pretrain once. Applies only to GNN representations (`Chemprop`, `AttentiveFP`).

## Outputs

Each run writes results to:

```text
results/<dataset>_<reprs>_<uq>_<model_type>_<split_mode>/
```

The main result file is:

```text
results.json
```

It stores per-repeat and per-round metrics including validation/test RMSE, validation/test R2, retrieval metrics when available, and additional Tanimoto statistics for novelty-aware acquisition runs.
