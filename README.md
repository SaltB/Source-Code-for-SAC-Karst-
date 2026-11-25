# SAC-Karst

SAC-Karst simulates monthly discharge at Niangziguan Spring. A Soft Actor-Critic (SAC) policy uses weather, water use, and past spring discharge to adjust the tank parameters for seven subregions. The hydrological model updates storage in each subregion and sums their outflows at the spring.

This repository contains the data, training code, and pretrained model for the main data split in *A Soft Actor-Critic–driven dynamically parameterized tank-model framework for karst spring discharge simulation*. It reproduces the SAC-Karst row in Table 2.

[Main split results](#main-split-results) · [Pretrained model](paper_model/) · [Experiment configurations](configs/)

## Installation

The supplied configuration uses a CUDA-capable NVIDIA GPU. Run the following commands from the repository root.

```bash
conda create -n sac-karst python=3.12 pip -y
conda activate sac-karst
python -m pip install -r requirements.txt
```

## Quick start

Contact the paper’s corresponding author to request the monthly discharge observations for Niangziguan Spring. Before running either workflow, save the data as `data/Q.csv` with one row per month from January 1959 through December 2024. The `Date` column gives the observation month and the `Q` column gives discharge in m³/s. The repository includes the other five input files.

### Reproduce Table 2 with the pretrained model

The evaluation script loads the checkpoint from episode 837 and predicts monthly discharge for the training, validation, and test periods.

```bash
python scripts/evaluate_sac_particle_filter.py --results-dir paper_model --config configs/paper_evaluation.json --output-dir results/paper_eval
python verify.py paper results/paper_eval
```

Monthly predictions are written to `results/paper_eval/tables/`. On a successful check, `verify.py` writes the metrics for all three periods to `results/paper_eval/table2_recomputed.csv`.

### Check the first 20 training episodes

```bash
python scripts/run_sac_training.py --config configs/emc_c1_r7_pf_repro.json --run verify20 --episodes 20
python verify.py train20 results/sac/runs/verify20/tables/c1_r7_pf_repro20_log.csv
```

The first command recalibrates the tank model and trains the policy from scratch with seed 42. Each episode covers the training period one month at a time. Replay uses training months only, and validation NSE determines the selected checkpoint. The second command compares all 38 shared log fields with the archived run, episode by episode.

<details>
<summary>Reference environment for exact numerical checks</summary>

The first 20 episodes matched the archived log exactly on Windows 11 with Python 3.13.5, a local build of NumPy 1.26.4, PyTorch 2.7.1+cu128, and an NVIDIA GeForce RTX 4050 Laptop GPU. The installation example uses Python 3.12, for which NumPy 1.26.4 has prebuilt binaries. Other builds or GPUs can produce floating-point differences.

</details>

## Main split results

| Period | Months | NSE | RMSE (m³/s) | MAE (m³/s) | MAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| Training | Jan 1959 – Dec 1992 | 0.91 | 0.75 | 0.47 | 4.40% |
| Validation | Jan 1993 – Dec 1997 | 0.73 | 0.59 | 0.49 | 7.18% |
| Test | Jan 1998 – Dec 2007 | 0.78 | 0.41 | 0.33 | 5.01% |

The evaluation produces 588 monthly predictions across the three periods. [Full-precision metrics](verification/table2_recomputed.csv)

## Data and source code

The six input CSVs contain observed discharge at the spring, static attributes for the seven subregions, and monthly records of precipitation, relative humidity, temperature, and water use for power generation. The input series extend through 2024 so the water-use trend can be extracted over the same record as in the original experiment. The policy uses observed discharge from one and two months earlier. At the start of the record, the first observation fills unavailable lags. The training configuration sets the dates used for each split. [Input data](data/) · [Static attributes](data/niangziguan_subregion_mean_attributes.csv) · [Training configuration](configs/emc_c1_r7_pf_repro.json)

| Module | Role |
| --- | --- |
| [features.py](src/sac_karst/sac/features.py) | Aligns inputs by month and subregion and builds features for the policy network. |
| [emc.py](src/sac_karst/sac/actors/emc.py) | Defines the SAC policy network that adjusts the tank parameters. |
| [environment.py](src/sac_karst/sac/environment.py) | Converts a policy action into tank coefficients, advances the model by one month, and computes discharge and reward. |
| [dynamics.py](src/sac_karst/epikarst_matrix_conduit/dynamics.py) | Computes storage changes and outflow in the epikarst, matrix, and conduit tanks. |
| [trainer.py](src/sac_karst/sac/trainer.py) | Manages experience replay, network updates, and checkpoint selection using validation Nash–Sutcliffe efficiency (NSE). |
