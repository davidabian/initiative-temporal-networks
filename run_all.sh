#!/usr/bin/env bash
set -euo pipefail

python download_datasets.py --all
python run_experiments.py
