#!/usr/bin/env python
"""
Reward comparison under a fully matched setting (Table 6 of the revised paper).

make_paper_artifacts.py writes T2_reward_comparison, which groups every reward run that exists for the
reference pair (some rewards were run with the earlier 5-feature state or an adaptive temperature).
This script keeps only runs that differ in the reward alone:

    ResNet32x4 -> ResNet8x4, CIFAR-100, clean teacher, tau fixed at 4, state H,M,V,S,K,E,G,P,
    warm-up 5, per-sample PPO policy, policy lr 1e-3, seeds 0/1/2.

    python src/make_reward_table_matched.py --root ./work

Writes ROOT/paper_artifacts/T2b_reward_matched.{md,tex}.
"""
import argparse, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runlib as L
from make_paper_artifacts import Table, paired, fmt_delta

SF = "H,M,V,S,K,E,G,P"


def base(a):
    return (a["dataset"] == "cifar100" and a["teacher_arch"] == "resnet32x4" and a["arch"] == "resnet8x4"
            and L.condition(a) == "clean" and a.get("train_fraction", 1.0) == 1.0)


def is_matched_rukd(a):
    return (base(a) and a["method"] == "rukd" and a.get("fix_tau") == 4.0 and a.get("state_features") == SF
            and a.get("warmup") == 5 and a.get("granularity") == "sample" and a.get("policy_mode", "ppo") == "ppo"
            and a.get("fix_m") is None and a.get("fix_lam") is None and a.get("policy_lr") == 1e-3)


def is_kd(a):
    return base(a) and a["method"] == "kd" and a.get("kd_ce_w") == 1.0 and a.get("kd_w") == 0.9 and a.get("kd_T") == 4.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains runs/")
    a = ap.parse_args()
    runs = [r for r in L.load_runs(os.path.join(a.root, "runs")) if L.is_default_protocol(r["args"])]
    out = os.path.join(a.root, "paper_artifacts"); os.makedirs(out, exist_ok=True)
    by_seed = lambda rs: {r["args"]["seed"]: L.acc(r) for r in rs}
    ece = lambda rs: L.mean_std([r["summary"].get("final_test_ece") for r in rs])[0]

    kd = [r for r in runs if is_kd(r["args"])]
    groups = defaultdict(list)
    for r in runs:
        if is_matched_rukd(r["args"]):
            groups[r["args"]["reward"]].append(r)

    T = Table("T2b_reward_matched",
              "Reward design with everything else fixed (ResNet32×4 → ResNet8×4, CIFAR-100, clean teacher, "
              "τ = 4, 8-feature state, 3 seeds). Δ and paired t-test p-values are against KD.",
              ["Reward", "Acc.", "ECE", "Δ vs KD"])
    T.add(["KD (fixed weights)", L.mean_std([L.acc(r) for r in kd])[0] + f" ({len(kd)})", ece(kd), "–"])
    order = ["train_loss", "val_progress", "val_align", "label_align", "label_cos", "val_acc"]
    for rw in sorted(groups, key=lambda k: order.index(k) if k in order else 99):
        rs = groups[rw]
        name = rw + (" (submitted)" if rw == "train_loss" else "") + (" ★" if rw == "label_align" else "")
        T.add([name, L.mean_std([L.acc(r) for r in rs])[0] + f" ({len(rs)})", ece(rs),
               fmt_delta(paired(by_seed(rs), by_seed(kd)))])
    T.notes.append("★ = reward used for all other experiments.")
    T.write(out)
    print(open(os.path.join(out, T.name + ".md")).read())


if __name__ == "__main__":
    main()
