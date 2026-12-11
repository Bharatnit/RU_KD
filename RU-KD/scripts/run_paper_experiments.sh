#!/usr/bin/env bash
# All experiments of the paper, in the order we ran them. Re-running is safe: finished runs are skipped
# and interrupted runs resume. Usage: bash scripts/run_paper_experiments.sh [WORK_DIR] [PARALLEL_JOBS]
# Expects ./mdistiller (with download_ckpts/cifar_teachers), ./data (CIFAR) and, for ImageNet-100,
# ./data/imagenet100_256 (see src/prep_imagenet100.py).
set -e
cd "$(dirname "$0")/.."
ROOT=${1:-./work}; JOBS=${2:-4}
mkdir -p "$ROOT/logs"
python src/make_queues.py --root "$ROOT" --code ./src --mdistiller ./mdistiller \
    --cifar_dir ./data --in100_dir ./data/imagenet100_256
run() { python src/run_queue.py "$ROOT/queues/$1.txt" --jobs "$2" --log_dir "$ROOT/logs"; }

run tier0_teachers_cifar "$JOBS"        # CIFAR teachers we train ourselves (others: mdistiller checkpoints)
run tier0_weak_teacher 1                # ResNet32x4 trained on 20% of the data
run safe_baselines "$JOBS"              # CE / KD / DKD / rule-based KD baselines
run mbv2_baselines "$JOBS"
run pilot3 "$JOBS"                      # pilot used to fix the RU-KD configuration
python src/pilot3_decision.py --root "$ROOT"
run final_cifar "$JOBS"                 # RU-KD main results + all CIFAR analyses
run tier10_corrupt_extra "$JOBS"
if [ -d ./data/imagenet100_256 ]; then
  run tier0_teachers_imagenet100 1
  run final_imagenet100 1
fi
echo "Done. Next: bash scripts/reproduce_tables.sh $ROOT"
