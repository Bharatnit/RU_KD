#!/usr/bin/env bash
# CPU check of the full pipeline on synthetic data (about a minute). Accuracies are meaningless here.
set -e
cd "$(dirname "$0")/.."
OUT=$(mktemp -d)
C="--dataset fake --val_size 200 --epochs 3 --batch_size 64 --workers 0 --out_dir $OUT"
python src/rukd_train.py $C --arch tiny_t --method ce --run_name teacher
T=$OUT/teacher/final.pth
python src/rukd_train.py $C --arch tiny_s --teacher_arch tiny_t --teacher_ckpt $T --method kd
python src/rukd_train.py $C --arch tiny_s --teacher_arch tiny_t --teacher_ckpt $T --method dkd --dkd_warmup 1
python src/rukd_train.py $C --arch tiny_s --teacher_arch tiny_t --teacher_ckpt $T --method ukd --ukd_weighting gradagree
python src/rukd_train.py $C --arch tiny_s --teacher_arch tiny_t --teacher_ckpt $T --method rukd --warmup 1 \
    --reward label_align --state_features H,M,V,S,K,E,G,P --policy_lr 1e-3 --fix_tau 4.0 --teacher_corrupt 0.3
echo "Smoke test passed. Outputs in $OUT"
