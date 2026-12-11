#!/usr/bin/env bash

set -e
cd "$(dirname "$0")/.."
ROOT=${1:-./work}; JOBS=${2:-4}
mkdir -p "$ROOT/logs"
python src/make_queues.py --root "$ROOT" --code ./src --mdistiller ./mdistiller \
    --cifar_dir ./data --in100_dir ./data/imagenet100_256
run() { python src/run_queue.py "$ROOT/queues/$1.txt" --jobs "$2" --log_dir "$ROOT/logs"; }

run tier0_teachers_cifar "$JOBS"        
run tier0_weak_teacher 1                
run safe_baselines "$JOBS"              
run mbv2_baselines "$JOBS"
run pilot3 "$JOBS"                      
python src/pilot3_decision.py --root "$ROOT"
run final_cifar "$JOBS"                 
run tier10_corrupt_extra "$JOBS"
if [ -d ./data/imagenet100_256 ]; then
  run tier0_teachers_imagenet100 1
  run final_imagenet100 1
fi
echo "Done. Next: bash scripts/reproduce_tables.sh $ROOT"
