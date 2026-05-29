# initiative-temporal-networks

Reproducibility code for the article:

> Abián, D., Ilarri, S., Trillo-Lado, R., and Bernad, J. *Initiative in Directed Temporal Networks: An Order-Based Measure for Early-Weighted Directionality*.

This repository contains the code used to reproduce the synthetic benchmark, empirical preprocessing, descriptive summaries, cross-site analyses, and figures associated with the article. The study introduces an order-based measure of initiative in directed temporal networks: a node-level or community-level proxy for early-weighted outgoing boundary-crossing behavior in temporal incident sequences.

The repository intentionally does not redistribute third-party source datasets, raw Stack Exchange XML files, source edge lists, or derived temporal edge lists. Instead, `download_datasets.py` downloads public source files from their original providers and reconstructs the normalized empirical inputs locally.

## Repository contents

```text
initiative-temporal-networks/
├─ README.md
├─ LICENSE
├─ CITATION.cff
├─ .gitignore
├─ requirements.txt
├─ environment.yml
├─ download_datasets.py
├─ run_experiments.py
└─ run_all.sh
```

## Installation

### Using `pip`

```bash
python3 -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Using `conda`

```bash
conda env create -f environment.yml
conda activate initiative-temporal-networks
```

## Reconstruct empirical inputs

To download the public source datasets and create the normalized empirical input files used by `run_experiments.py`:

```bash
python download_datasets.py --all
```

By default, this creates:

```text
data_raw/       downloaded source files and extracted XML files
input_nets/     normalized temporal edge-list inputs for run_experiments.py
```

These directories are intentionally excluded from version control.

To prepare only the benchmark-style temporal communication datasets:

```bash
python download_datasets.py --benchmark-only
```

To prepare only the Stack Exchange datasets:

```bash
python download_datasets.py --stackexchange-only
```

## Data sources and preprocessing

### Benchmark-style temporal communication networks

The script downloads the following datasets from their original providers:

| Dataset                | Source URL                                                      | Local normalized output                 |
| ---------------------- | --------------------------------------------------------------- | --------------------------------------- |
| CollegeMsg             | `https://snap.stanford.edu/data/CollegeMsg.txt.gz`              | `input_nets/CollegeMsg.txt`             |
| email-Eu-core-temporal | `https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz`  | `input_nets/email-Eu-core-temporal.txt` |
| email-dnc              | `https://nrvis.com/download/data/dynamic/email-dnc.zip`         | `input_nets/email-dnc.edges`            |
| ia-radoslaw-email      | `https://nrvis.com/download/data/dynamic/ia-radoslaw-email.zip` | `input_nets/ia-radoslaw-email.edges`    |

For SNAP gzip files, the script decompresses the source text edge list. For Network Repository ZIP files, the script extracts the edge-list-like file from the archive. The analysis code excludes self-events and treats repeated directed events at the same timestamp as one directed presence event.

### Stack Exchange networks

The Stack Exchange analyses use the public Stack Exchange Data Dump hosted by the Internet Archive. The script downloads site-specific `.7z` archives and extracts `Posts.xml` and `Users.xml`.

| Site           | Source URL                                                                | Local normalized output                              |
| -------------- | ------------------------------------------------------------------------- | ---------------------------------------------------- |
| Mathematics    | `https://archive.org/download/stackexchange/math.stackexchange.com.7z`    | `input_nets/pairwise_stackexchange_math.csv`         |
| Physics        | `https://archive.org/download/stackexchange/physics.stackexchange.com.7z` | `input_nets/pairwise_stackexchange_physics.csv`      |
| CrossValidated | `https://archive.org/download/stackexchange/stats.stackexchange.com.7z`   | `input_nets/pairwise_stackexchange_stat.csv`         |
| MathOverflow   | `https://archive.org/download/stackexchange/mathoverflow.net.7z`          | `input_nets/pairwise_stackexchange_mathoverflow.csv` |

For each Stack Exchange site, the preprocessing maps site-specific user identifiers to Stack Exchange network-wide account identifiers when available. It then creates directed temporal answer-to-questioner events:

```text
answerer_account_id -> questioner_account_id at answer_creation_time
```

Self-events are excluded. For each ordered pair and timestamp, the empirical analysis treats repeated events as one directed presence event.

The generated `input_nets/` files are local working files and are not redistributed in this repository.

## Reproduce the analyses

After preparing `input_nets/`, run all experiments:

```bash
python run_experiments.py
```

This creates:

```text
out/
├─ synthetic/
│  ├─ synthetic_aggregate.csv
│  └─ figures/
│     ├─ fig_rho_auc_vs_mutau_sigma1_sigma3_1col.pdf
│     └─ fig_rho_auc_vs_mutau_sigma1_sigma3_1col.png
├─ pairwise/
│  ├─ pairwise_file_summaries.csv
│  ├─ pairwise_*_node_metrics.csv
│  ├─ pairwise_spearman_iota_and_outfrac.csv
│  └─ pairwise_spearman_iota_fe_and_outfrac_fe.csv
└─ descriptive/
   ├─ descriptive_initiative_summary.csv
   └─ iota_kde_plots/
      └─ *.pdf
```

The full synthetic benchmark used in the article runs:

```bash
python run_experiments.py --synthetic-only --N 200 --T 8 --epsilon 0.40 --R 2000 --B 5000 --sigma-tau-list 1,2,3
```

The empirical pairwise analysis runs:

```bash
python run_experiments.py --pairwise-only
```

The empirical descriptive summaries run:

```bash
python run_experiments.py --descriptive-only
```

To run the full workflow through a shell wrapper:

```bash
chmod +x run_all.sh
./run_all.sh
```

## Quick smoke test

A short synthetic-only test can be run without downloading empirical data:

```bash
python run_experiments.py --synthetic-only --N 40 --T 8 --epsilon 0.40 --R 20 --B 100 --sigma-tau-list 1,3 --mu-tau-list 2,5,7 --out-dir out_smoke
```

## Supplementary results and figures

The supplementary numerical results and figures used in the article are archived separately on Zenodo:

> Results and figures DOI: `https://doi.org/10.5281/zenodo.20435924`

This repository is the companion software record.

## Citation

If you use this code or outputs generated with it in scientific, academic, or technical work, please cite the primary article:

> Abián, D., Ilarri, S., Trillo-Lado, R., and Bernad, J. *Initiative in Directed Temporal Networks: An Order-Based Measure for Early-Weighted Directionality*.

## License

The code in this repository is released under the MIT License. See `LICENSE`.

This repository does not redistribute third-party datasets. Users are responsible for complying with the terms and licenses of the original data providers.
