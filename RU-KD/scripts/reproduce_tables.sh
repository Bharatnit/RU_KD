#!/usr/bin/env bash
# Build every table and figure of the paper from a folder that contains runs/.
# Usage: bash scripts/reproduce_tables.sh [ROOT] [CIFAR-100-C dir]
set -e
cd "$(dirname "$0")/.."
ROOT=${1:-./work}
if [ -n "$2" ]; then   # corruption robustness (writes robustness.json into each run folder)
  python src/eval_robustness.py --runs "$ROOT/runs/cifar100_*" --cifar_c_dir "$2" --amp
fi
python src/make_paper_artifacts.py --root "$ROOT"
python src/make_reward_table_matched.py --root "$ROOT"
echo "Tables and figures written to $ROOT/paper_artifacts"
