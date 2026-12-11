#!/usr/bin/env bash

set -e
cd "$(dirname "$0")/.."
ROOT=${1:-./work}
if [ -n "$2" ]; then   
  python src/eval_robustness.py --runs "$ROOT/runs/cifar100_*" --cifar_c_dir "$2" --amp
fi
python src/make_paper_artifacts.py --root "$ROOT"
python src/make_reward_table_matched.py --root "$ROOT"
echo "Tables and figures written to $ROOT/paper_artifacts"
