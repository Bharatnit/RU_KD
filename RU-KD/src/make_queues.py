#!/usr/bin/env python
"""
Generate every experiment of the revision as queue files (one command per line).

    python src/make_queues.py --root ./work --code ./src --mdistiller ./mdistiller \
        --cifar_dir ./data --in100_dir ./data/imagenet100_256

Edit the PAIRS tables below only if you change the teacher-student pairs.
The defaults below are the settings used for the paper (final_cifar / final_imagenet100 queues).
"""
import argparse, os

p = argparse.ArgumentParser()
p.add_argument("--root", required=True, help="output folder for runs/, logs/, queues/ (use persistent storage on Colab)")
p.add_argument("--code", required=True, help="folder that contains rukd_train.py")
p.add_argument("--mdistiller", default="./mdistiller")
p.add_argument("--cifar_dir", default="./data")
p.add_argument("--in100_dir", default="./data/imagenet100_256")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--workers", type=int, default=3)
p.add_argument("--in100_epochs", type=int, default=40)
p.add_argument("--mbv2_fp32", action="store_true", help="run CIFAR MobileNetV2 students in fp32 (if bf16 hurt it)")
p.add_argument("--mbv2_lr", type=float, default=0.05,
               help="CIFAR MobileNetV2 student lr (0.01 underfits at batch 128 / 100 epochs; set after the lr check)")
p.add_argument("--rukd_main", default="--reward label_align --state_features H,M,V,S,K,E,G,P --policy_lr 1e-3 --fix_tau 4.0",
               help="flags of the main RU-KD configuration (paper setting; chosen by pilot3_decision.py)")
a = p.parse_args()

RUNS = os.path.join(a.root, "runs")
TEACH = os.path.join(a.root, "teachers")
MD = os.path.join(a.mdistiller, "download_ckpts", "cifar_teachers")
PY = f"python {os.path.join(a.code, 'rukd_train.py')}"
SEEDS = [int(s) for s in a.seeds.split(",")]
COMMON = f"--amp --workers {a.workers} --mdistiller_root {a.mdistiller}"


def own(name):
    return os.path.join(TEACH, name, "final.pth")


# dataset -> list of (pair id, teacher arch, teacher ckpt, student arch, student lr, dkd beta, wd)
PAIRS = {
    "cifar100": [
        ("r32x4_r8x4", "resnet32x4", f"{MD}/resnet32x4_vanilla/ckpt_epoch_240.pth", "resnet8x4", 0.05, 8.0, 5e-4),
        ("wrn402_wrn162", "wrn_40_2", f"{MD}/wrn_40_2_vanilla/ckpt_epoch_240.pth", "wrn_16_2", 0.05, 6.0, 5e-4),
        ("r50_mbv2", "ResNet50", f"{MD}/ResNet50_vanilla/ckpt_epoch_240.pth", "MobileNetV2", a.mbv2_lr, 8.0, 5e-4),
        ("r34_r18", "resnet34_cifar", own("cifar100_resnet34_cifar"), "resnet18_cifar", 0.05, 8.0, 5e-4),
    ],
    "cifar10": [
        ("r34_r18", "resnet34_cifar", own("cifar10_resnet34_cifar"), "resnet18_cifar", 0.05, 8.0, 5e-4),
        ("wrn402_wrn162", "wrn_40_2", own("cifar10_wrn_40_2"), "wrn_16_2", 0.05, 8.0, 5e-4),
        ("r50_mbv2", "ResNet50", own("cifar10_ResNet50"), "MobileNetV2", a.mbv2_lr, 8.0, 5e-4),
    ],
    "imagenet100": [
        ("r101_r34", "resnet101", own("imagenet100_resnet101"), "resnet34", 0.05, 8.0, 1e-4),
        ("r50_mbv2", "resnet50", own("imagenet100_resnet50"), "mobilenet_v2", 0.05, 8.0, 4e-5),
    ],
}


def data_args(ds):
    if ds == "imagenet100":
        return (f"--dataset imagenet100 --data_dir {a.in100_dir} --channels_last --workers 10 "
                f"--epochs {a.in100_epochs}")
    return f"--dataset {ds} --data_dir {a.cifar_dir}"


def cmd(ds, pair, method, seed, extra="", out=RUNS):
    pid, t, tck, s, lr, beta, wd = pair
    base = f"{PY} {data_args(ds)} {COMMON} --out_dir {out} --arch {s} --lr {lr} --wd {wd} --seed {seed}"
    if a.mbv2_fp32 and s == "MobileNetV2" and ds != "imagenet100":
        base += " --no_amp"
    if method == "ce":
        return f"{base} --method ce {extra}".strip()
    base += f" --teacher_arch {t} --teacher_ckpt {tck}"
    if method == "kd":
        return f"{base} --method kd --kd_ce_w 1.0 --kd_w 0.9 {extra}".strip()
    if method == "kd_std":   # mdistiller default KD weights (0.1 CE, 0.9 KD)
        return f"{base} --method kd --kd_ce_w 0.1 --kd_w 0.9 --run_name {ds}_{t}-{s}_kdstd_s{seed} {extra}".strip()
    if method == "dkd":
        return f"{base} --method dkd --dkd_beta {beta} {extra}".strip()
    if method.startswith("ukd"):
        return f"{base} --method ukd --ukd_weighting {method.split(':')[1]} {extra}".strip()
    return f"{base} --method rukd {a.rukd_main} {extra}".strip()


def pair(ds, pid):
    return [x for x in PAIRS[ds] if x[0] == pid][0]


Q = {}
# ---------------- teachers we must train ourselves ----------------
Q["tier0_teachers_cifar"] = [
    f"{PY} --dataset {ds} --data_dir {a.cifar_dir} {COMMON} --out_dir {TEACH} --arch {arch} --method ce "
    f"--epochs 240 --lr 0.05 --wd 5e-4 --seed 0 --run_name {ds}_{arch}"
    for ds, arch in [("cifar100", "resnet34_cifar"), ("cifar10", "resnet34_cifar"), ("cifar10", "wrn_40_2"),
                     ("cifar10", "ResNet50")]]
Q["tier0_teachers_imagenet100"] = [
    f"{PY} {data_args('imagenet100')} {COMMON} --out_dir {TEACH} --arch {arch} --method ce --pretrained "
    f"--epochs 15 --lr 0.01 --wd 1e-4 --seed 0 --run_name imagenet100_{arch}"
    for arch in ["resnet101", "resnet50"]]

# ---------------- tier 1: pilot (go / no-go) ----------------
P = pair("cifar100", "r32x4_r8x4")
Q["tier1_pilot"] = [cmd("cifar100", P, "ce", 0), cmd("cifar100", P, "kd", 0), cmd("cifar100", P, "kd_std", 0),
                    cmd("cifar100", P, "rukd", 0, "--reward train_loss"),
                    cmd("cifar100", P, "rukd", 0, "--reward val_progress")]

# ---------------- tier 2: main results, matched baselines, >=3 seeds ----------------
Q["tier2_main_cifar100"] = [cmd("cifar100", pr, m, sd) for pr in PAIRS["cifar100"]
                            for m in ["ce", "kd", "dkd", "rukd"] for sd in SEEDS]
Q["tier2_main_cifar10"] = [cmd("cifar10", pr, m, sd) for pr in PAIRS["cifar10"]
                           for m in ["ce", "kd", "dkd", "rukd"] for sd in SEEDS]
Q["tier2_main_imagenet100"] = [cmd("imagenet100", pr, m, 0) for pr in PAIRS["imagenet100"]
                               for m in ["kd", "rukd", "dkd", "ce"]]

# ---------------- tier 3: RL vs simpler alternatives + reward comparison (R2.2, R2.4, R3a) ----------------
Q["tier3_simpler_and_reward"] = [
    cmd("cifar100", pair("cifar100", pid), m, sd, ex)
    for pid in ["r32x4_r8x4", "r50_mbv2"] for sd in SEEDS
    for m, ex in [("ukd:entropy", ""), ("ukd:threshold", ""), ("ukd:gradagree", ""),
                  ("rukd", "--policy_mode random"), ("rukd", "--reward train_loss"),
                  ("rukd", "--reward val_progress"), ("rukd", "--reward val_align")]]

# ---------------- tier 4: component interactions (factorial) + state ablation (R3e) ----------------
fix = {"m": "--fix_m 1.0", "t": "--fix_tau 4.0", "l": "--fix_lam 0.9"}
combos = ["m", "t", "l", "mt", "ml", "tl"]  # none fixed = full RU-KD (tier 2), all fixed = KD (tier 2)
if "--fix_tau" in a.rukd_main:   # main configuration already fixes tau: only the m / lambda factors remain
    combos = ["m", "l", "ml"]
Q["tier4_ablation"] = [cmd("cifar100", P, "rukd", sd, " ".join(fix[c] for c in cb)) for cb in combos
                       for sd in SEEDS]
Q["tier4_ablation"] += [cmd("cifar100", P, "rukd", sd, ex) for sd in SEEDS[:2] for ex in
                        ["--state_features P", "--state_features M,V,S,P", "--state_features H,M,V,P",
                         "--granularity batch"]]

# ---------------- tier 5: sensitivity (R3g warm-up, R3i temperature range) ----------------
Q["tier5_sensitivity"] = [cmd("cifar100", P, "rukd", sd, f"--warmup {w}") for w in [0, 2, 10, 20]
                          for sd in SEEDS[:2]]
if "--fix_tau" not in a.rukd_main:
    Q["tier5_sensitivity"] += [cmd("cifar100", P, "rukd", sd, f"--tau_min {lo} --tau_max {hi} --init_tau {(lo+hi)/2}")
                               for lo, hi in [(1, 4), (1, 10), (4, 8)] for sd in SEEDS[:2]]
else:   # tau is fixed: report sensitivity to the fixed value instead
    Q["tier5_sensitivity"] += [cmd("cifar100", P, "rukd", sd, f"--fix_tau {t}") for t in [2.0, 6.0] for sd in SEEDS[:2]]

# ---------------- tier 6: robustness (R3b) - label noise and long tail ----------------
Q["tier6_robustness"] = [cmd("cifar100", P, m, sd, ex) for sd in SEEDS[:2] for m in ["kd", "dkd", "rukd"]
                         for ex in ["--label_noise 0.2", "--label_noise 0.4", "--imbalance_ratio 100"]]

# ---------------- tier 7: scalability (R1.6) - data size and student capacity ----------------
Q["tier7_scalability"] = [cmd("cifar100", P, m, sd, f"--train_fraction {f}") for f in [0.1, 0.25, 0.5]
                          for m in ["kd", "rukd"] for sd in SEEDS[:2]]
W = pair("cifar100", "wrn402_wrn162")
for s_arch in ["wrn_16_1", "wrn_40_1"]:
    W2 = (W[0], W[1], W[2], s_arch, W[4], W[5], W[6])
    Q["tier7_scalability"] += [cmd("cifar100", W2, m, sd) for m in ["kd", "rukd"] for sd in SEEDS[:2]]

# ---------------- tier 8: cost profiling (R1.4, R1.5, R2.5, R3c) ----------------
PROF = os.path.join(a.root, "profile")
Q["tier8_profile"] = []
for ds in ["cifar100", "imagenet100"]:
    for pr in PAIRS[ds][:2 if ds == "cifar100" else 1]:
        for m in ["ce", "kd", "dkd", "rukd"]:
            Q["tier8_profile"].append(cmd(ds, pr, m, 0, "--epochs 3 --warmup 1 --profile --probe_epochs ''",
                                          out=PROF))

# ---------------- pilot 2 (after pilot 1): reward redesign + unreliable teacher ----------------
Q["pilot2"] = [
    cmd("cifar100", P, "rukd", 0, "--reward label_align"),
    cmd("cifar100", P, "rukd", 0, "--reward val_align"),
    cmd("cifar100", P, "ukd:gradagree", 0),
    cmd("cifar100", P, "rukd", 0, "--reward label_align --state_features H,M,V,S,K,E,G,P"),
    cmd("cifar100", P, "kd", 0, "--teacher_corrupt 0.3"),
    cmd("cifar100", P, "dkd", 0, "--teacher_corrupt 0.3"),
    cmd("cifar100", P, "ukd:gradagree", 0, "--teacher_corrupt 0.3"),
    cmd("cifar100", P, "rukd", 0, "--reward label_align --teacher_corrupt 0.3"),
    cmd("cifar100", P, "rukd", 0, "--reward label_align --state_features H,M,V,S,K,E,G,P --teacher_corrupt 0.3"),
]
# realistic unreliable teacher: ResNet32x4 trained on only 20% of the student's training data
WEAK = os.path.join(TEACH, "cifar100_resnet32x4_frac0.2", "final.pth")
Q["tier0_weak_teacher"] = [
    f"{PY} --dataset cifar100 --data_dir {a.cifar_dir} {COMMON} --out_dir {TEACH} --arch resnet32x4 --method ce "
    f"--epochs 240 --lr 0.05 --wd 5e-4 --seed 0 --train_fraction 0.2 --run_name cifar100_resnet32x4_frac0.2"]
PW = ("r32x4weak_r8x4", "resnet32x4", WEAK, "resnet8x4", 0.05, 8.0, 5e-4)


def weak_cmd(method, seed, extra=""):
    c = cmd("cifar100", PW, method, seed, extra)
    name = {"kd": "kd", "dkd": "dkd", "rukd": "rukd", "ukd:gradagree": "ukdga", "ukd:entropy": "ukdent",
            "ukd:threshold": "ukdthr"}[method]
    return c + f" --run_name cifar100_weakT-resnet8x4_{name}_s{seed}"


# ---------------- unreliable-teacher study (main evidence for uncertainty-awareness) ----------------
Q["tier9_unreliable_teacher"] = [cmd("cifar100", P, m, sd, f"--teacher_corrupt {f}")
                                 for f in [0.1, 0.3, 0.5] for m in ["kd", "dkd", "ukd:gradagree", "ukd:threshold", "rukd"]
                                 for sd in SEEDS]
Q["tier9_unreliable_teacher"] += [weak_cmd(m, sd) for m in ["kd", "dkd", "ukd:gradagree", "ukd:threshold", "rukd"]
                                  for sd in SEEDS]

# ---------------- pilot 3 (19 Nov): last fair test of the RL controller + variance + weak teacher ----------------
G8 = "--state_features H,M,V,S,K,E,G,P --policy_lr 1e-3"
Q["pilot3"] = [
    cmd("cifar100", P, "rukd", 0, f"--reward label_cos {G8}"),
    cmd("cifar100", P, "rukd", 1, f"--reward val_align {G8}"),
    cmd("cifar100", P, "rukd", 0, f"--reward label_align {G8} --teacher_corrupt 0.3"),   # resumes the crashed run
    cmd("cifar100", P, "rukd", 0, f"--reward label_cos {G8} --teacher_corrupt 0.3"),
    cmd("cifar100", P, "rukd", 0, f"--reward label_align {G8} --fix_tau 4.0 --teacher_corrupt 0.3"),
    cmd("cifar100", P, "kd", 1, "--teacher_corrupt 0.3"),
    cmd("cifar100", P, "ukd:gradagree", 1, "--teacher_corrupt 0.3"),
    weak_cmd("kd", 0), weak_cmd("dkd", 0), weak_cmd("ukd:gradagree", 0),
    weak_cmd("rukd", 0, f"--reward label_cos {G8}").replace("_rukd_s0", "_rukdcos_s0"),
]
# MobileNetV2 learning-rate / precision check (CE student, seed 0): lr 0.01 gave 51.8% (literature 64.6%)
MB = pair("cifar100", "r50_mbv2")
Q["pilot3"] += [cmd("cifar100", (MB[0], MB[1], MB[2], MB[3], lr, MB[5], MB[6]), "ce", 0, ex)
                for lr, ex in [(0.02, ""), (0.05, ""), (0.02, "--no_amp")]]

# ---------------- baselines only (valid whatever RU-KD configuration is chosen) ----------------
Q["baselines_cifar"] = [l for k in ["tier2_main_cifar100", "tier2_main_cifar10"] for l in Q[k] if "--method rukd" not in l]
Q["baselines_imagenet100"] = [l for l in Q["tier2_main_imagenet100"] if "--method rukd" not in l]
Q["safe_baselines"] = [l for l in Q["baselines_cifar"] if "MobileNetV2" not in l] + \
    [l for l in Q["tier9_unreliable_teacher"] if "--method rukd" not in l] + \
    [l for l in Q["tier3_simpler_and_reward"] if "--method ukd" in l and "MobileNetV2" not in l]
Q["mbv2_baselines"] = [l for l in Q["baselines_cifar"] if "MobileNetV2" in l] + \
    [l for l in Q["tier3_simpler_and_reward"] if "--method ukd" in l and "MobileNetV2" in l]
Q["rukd_main_all"] = [l for k in ["tier2_main_cifar100", "tier2_main_cifar10", "tier2_main_imagenet100"]
                      for l in Q[k] if "--method rukd" in l]

# ---------------- extra: does the learned policy / state matter when the teacher is wrong? (R2.4, R3e, R3f) ----
Q["tier10_corrupt_extra"] = [cmd("cifar100", P, "rukd", sd, f"{x} --teacher_corrupt 0.3")
                             for x in ["--policy_mode random", "--state_features P", "--state_features H,M,V"]
                             for sd in (0, 1)]

# ---------------- final queues (after the pilot-3 decision) ----------------
Q["final_cifar"] = [l for l in Q["rukd_main_all"] if "imagenet100" not in l] + \
    Q["mbv2_baselines"] + Q["tier9_unreliable_teacher"] + Q["tier3_simpler_and_reward"] + Q["tier4_ablation"] + \
    [l for l in Q["tier8_profile"] if "cifar100" in l] + Q["tier5_sensitivity"] + Q["tier6_robustness"] + \
    Q["tier7_scalability"]
Q["final_imagenet100"] = Q["baselines_imagenet100"] + [l for l in Q["rukd_main_all"] if "imagenet100" in l] + \
    [l for l in Q["tier8_profile"] if "imagenet100" in l]

os.makedirs(os.path.join(a.root, "queues"), exist_ok=True)
for k, v in Q.items():
    f = os.path.join(a.root, "queues", k + ".txt")
    open(f, "w").write("\n".join(v) + "\n")
    print(f"{k:32s} {len(v):4d} runs -> {f}")
print("total runs:", sum(len(v) for v in Q.values()))
