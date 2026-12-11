#!/usr/bin/env python
"""
Build every table and figure of the revised paper directly from the run folders.
No number is typed by hand (this is the answer to R2.3: tables can no longer disagree).

    python src/make_paper_artifacts.py --root ./work
          [--main "<RUKD_MAIN flags>"]     (default: read from ROOT/decision.json)

Writes ROOT/paper_artifacts/:
  T1_main_results.{tex,md}          main table, matched protocol, mean ± std, Δ and paired p vs KD / DKD
  T1b_literature.{tex,md}           published 240-epoch numbers, kept SEPARATE (R3j)
  T2_reward_comparison.{tex,md}     reward designs, final λ·m and τ (R2.2, R3a)
  T3_unreliable_teacher.{tex,md}    clean / 10/30/50% wrong / weak teacher × all methods (R2.4, R3b)
  T4_ablation.{tex,md}              which of m, τ, λ is adaptive; state features; granularity (R3e)
  T5_sensitivity.{tex,md}           warm-up length, temperature range (R3g, R3i)
  T6_robustness.{tex,md}            CIFAR-100-C, ECE, label noise, long tail (R3b; calibration claim)
  T7_scalability.{tex,md}           data fraction and student width (R1.6)
  T8_cost.{tex,md}                  s/epoch by component, peak memory, params, FLOPs (R1.4, R1.5, R2.5, R3c)
  F1_reward_collapse.png            λ·m and τ over training per reward (R2.2, R3a)
  F2_corruption_detection.png       λ·m and τ for wrong vs correct teacher outputs, AUROC (R3f)
  F3_policy_vs_uncertainty.png      actions vs teacher entropy / teacher-student KL (R3f)
  F4_unreliable_curve.png           accuracy vs fraction of wrong teacher outputs (R3b)
  F5_sensitivity.png, F6_scalability.png
  ARTIFACTS.md                      which artifact answers which reviewer comment + caveats found
"""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runlib as L
import rukd_train as R

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except Exception:
    plt = None
try:
    from scipy import stats
except Exception:
    stats = None

PAIR_LABEL = {"resnet32x4": "ResNet32×4", "resnet8x4": "ResNet8×4", "wrn_40_2": "WRN-40-2", "wrn_16_2": "WRN-16-2",
              "wrn_16_1": "WRN-16-1", "wrn_40_1": "WRN-40-1", "ResNet50": "ResNet-50", "MobileNetV2": "MobileNetV2",
              "resnet34_cifar": "ResNet-34", "resnet18_cifar": "ResNet-18", "resnet101": "ResNet-101",
              "resnet50": "ResNet-50", "resnet34": "ResNet-34", "mobilenet_v2": "MobileNetV2", "resnet18": "ResNet-18",
              "tiny_t": "Tiny-T", "tiny_s": "Tiny-S"}
DS_LABEL = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "imagenet100": "ImageNet-100", "fake": "Synthetic"}
LITERATURE = [  # CIFAR-100, 240-epoch protocol (CRD / DKD papers); kept separate from our 100-epoch results
    ("WRN-40-2 → WRN-16-2", 75.61, 73.26, 74.92, 76.24),
    ("ResNet32×4 → ResNet8×4", 79.42, 72.50, 73.33, 76.32),
    ("ResNet-50 → MobileNetV2", 79.34, 64.60, 67.35, 70.35),
]


def lab(x):
    return PAIR_LABEL.get(x, x)


# ------------------------------------------------------------------ output helpers
class Table:
    def __init__(self, name, caption, header):
        self.name, self.caption, self.header, self.rows, self.notes = name, caption, header, [], []

    def add(self, row):
        self.rows.append([str(c) for c in row])

    def write(self, out):
        if not self.rows:
            self.notes.append("NO DATA YET (runs not finished)")
        md = [f"**{self.name}**: {self.caption}", "", "| " + " | ".join(self.header) + " |",
              "|" + "---|" * len(self.header)]
        md += ["| " + " | ".join(r) + " |" for r in self.rows]
        md += [""] + [f"*{n}*" for n in self.notes]
        open(os.path.join(out, self.name + ".md"), "w").write("\n".join(md) + "\n")
        esc = lambda s: (s.replace("±", "$\\pm$").replace("→", "$\\rightarrow$").replace("×", "$\\times$")
                         .replace("Δ", "$\\Delta$").replace("λ", "$\\lambda$").replace("τ", "$\\tau$")
                         .replace("_", "\\_").replace("%", "\\%").replace("≈", "$\\approx$").replace("✓", "\\checkmark"))
        tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{esc(self.caption)}}}",
               f"\\label{{tab:{self.name}}}", "\\resizebox{\\linewidth}{!}{%",
               "\\begin{tabular}{" + "l" * 1 + "c" * (len(self.header) - 1) + "}", "\\toprule",
               " & ".join(esc(h) for h in self.header) + " \\\\", "\\midrule"]
        tex += [" & ".join(esc(c) for c in r) + " \\\\" for r in self.rows]
        tex += ["\\bottomrule", "\\end{tabular}}"]
        if self.notes:
            tex += ["\\\\[2pt]{\\footnotesize " + esc(" ".join(self.notes)) + "}"]
        tex += ["\\end{table}"]
        t = "\n".join(tex) + "\n"
        for a, b in (("\u2212", "$-$"), ("\u2013", "--"), ("\u00b7", "$\\cdot$"), ("\u03c1", "$\\rho$"),
                     ("\u2605", "$\\star$"), ("\u00b1", "$\\pm$"), ("\u00d7", "$\\times$"), ("\u2192", "$\\to$"),
                     ("\u03bb", "$\\lambda$"), ("\u03c4", "$\\tau$"), ("\u2713", "$\\checkmark$"), ("\u0394", "$\\Delta$")):
            t = t.replace(a, b)   # pdflatex-safe (no Unicode in the .tex tables)
        open(os.path.join(out, self.name + ".tex"), "w").write(t)


def paired(ref, base):
    """ref/base: dict seed -> acc. Returns (mean diff, p) over shared seeds."""
    common = sorted(set(ref) & set(base))
    if len(common) < 2:
        if len(common) == 1:
            return ref[common[0]] - base[common[0]], None
        return None, None
    d = np.array([ref[c] - base[c] for c in common])
    p = stats.ttest_rel([ref[c] for c in common], [base[c] for c in common]).pvalue if stats else None
    return float(d.mean()), (None if p is None or np.isnan(p) else float(p))


def fmt_delta(dp):
    d, p = dp
    if d is None:
        return "–"
    s = f"{d:+.2f}"
    if p is not None:
        s += f" (p={p:.3f})" if p >= 0.001 else " (p<0.001)"
    return s


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--main", default=None, help="RUKD_MAIN flags; default from ROOT/decision.json")
    ap.add_argument("--ref_teacher", default="resnet32x4")
    ap.add_argument("--ref_student", default="resnet8x4")
    ap.add_argument("--ref_dataset", default="cifar100")
    ap.add_argument("--epochs_cifar", type=int, default=100)
    ap.add_argument("--epochs_in", type=int, default=40)
    a = ap.parse_args()
    out = os.path.join(a.root, "paper_artifacts"); os.makedirs(out, exist_ok=True)
    main_flags = a.main
    if main_flags is None:
        dj = os.path.join(a.root, "decision.json")
        main_flags = json.load(open(dj))["RUKD_MAIN"] if os.path.exists(dj) else \
            "--reward label_cos --state_features H,M,V,S,K,E,G,P --policy_lr 1e-3"
    MAIN = L.main_signature_from_flags(main_flags, R)
    runs = L.load_runs(os.path.join(a.root, "runs"))
    prof_runs = L.load_runs(os.path.join(a.root, "profile")) if os.path.isdir(os.path.join(a.root, "profile")) else []
    caveats = []
    print(f"{len(runs)} finished runs; main RU-KD = {main_flags}")

    def ep_ok(x):
        return x["epochs"] == (a.epochs_in if x["dataset"] == "imagenet100" else a.epochs_cifar)

    def is_main(x):
        return x["method"] == "rukd" and L.rukd_signature(x) == MAIN

    def sel(cond="clean", dataset=None, teacher=None, student=None, pred=None, lr=None):
        res = []
        for r in runs:
            x = r["args"]
            if not ep_ok(x) or L.condition(x) != cond:
                continue
            if dataset and x["dataset"] != dataset: continue
            if teacher and x.get("teacher_arch") != teacher and x["method"] != "ce": continue
            if student and x["arch"] != student: continue
            if lr is not None and abs(x["lr"] - lr) > 1e-12: continue
            if pred and not pred(x): continue
            res.append(r)
        return res

    by_seed = lambda rs: {r["args"]["seed"]: L.acc(r) for r in rs}
    is_kd = lambda x: x["method"] == "kd" and x.get("kd_ce_w", 1.0) == 1.0
    is_dkd = lambda x: x["method"] == "dkd"
    is_ce = lambda x: x["method"] == "ce"

    # ============ T1 main results
    T1 = Table("T1_main_results", "Top-1 test accuracy (%) under one matched protocol (final epoch, mean ± std over seeds; "
               "n in brackets). Δ and paired t-test p-values are RU-KD minus the baseline over shared seeds.",
               ["Dataset", "Teacher → Student", "Teacher", "Student (CE)", "KD", "DKD", "RU-KD", "Δ vs KD", "Δ vs DKD"])
    pairs = sorted({(r["args"]["dataset"], r["args"]["teacher_arch"], r["args"]["arch"], r["args"]["lr"])
                    for r in runs if is_kd(r["args"]) and ep_ok(r["args"]) and L.condition(r["args"]) == "clean"},
                   key=lambda t: (["cifar10", "cifar100", "imagenet100", "fake"].index(t[0]) if t[0] in DS_LABEL else 9, t))
    pairs = [p for p in pairs if sel(dataset=p[0], student=p[2], pred=is_ce, lr=p[3])]
    for ds, t, s, lr in pairs:
        kd = sel(dataset=ds, teacher=t, student=s, pred=is_kd, lr=lr)
        dkd = sel(dataset=ds, teacher=t, student=s, pred=is_dkd, lr=lr)
        ce = sel(dataset=ds, student=s, pred=is_ce, lr=lr)
        ru = sel(dataset=ds, teacher=t, student=s, pred=is_main, lr=lr)
        tacc = [r["summary"]["teacher_test"]["acc"] for r in kd + dkd + ru if "teacher_test" in r["summary"]]
        cell = lambda rs: (lambda m: f"{m[0]} ({m[3]})" if m[3] else "–")(L.mean_std([L.acc(r) for r in rs]))
        T1.add([DS_LABEL.get(ds, ds), f"{lab(t)} → {lab(s)}", f"{np.mean(tacc):.2f}" if tacc else "–",
                cell(ce), cell(kd), cell(dkd), cell(ru), fmt_delta(paired(by_seed(ru), by_seed(kd))),
                fmt_delta(paired(by_seed(ru), by_seed(dkd)))])
        if ds == "cifar100" and s == "MobileNetV2" and abs(lr - 0.01) < 1e-9:
            caveats.append("MobileNetV2 rows use lr 0.01 (undertrained); use the corrected-lr runs.")
    T1.notes.append("All methods share the same teacher checkpoint, data split, augmentation, schedule and epochs "
                    f"({a.epochs_cifar} on CIFAR, {a.epochs_in} on ImageNet-100); the test set is never used for selection.")
    T1.write(out)

    T1b = Table("T1b_literature", "Published CIFAR-100 results under the standard 240-epoch protocol (CRD/DKD papers). "
                "Shown for reference only: not comparable with Table T1 (different schedule and epochs).",
                ["Teacher → Student", "Teacher", "Student", "KD", "DKD"])
    for row in LITERATURE:
        T1b.add([row[0]] + [f"{v:.2f}" for v in row[1:]])
    T1b.write(out)

    # reference pair helpers
    RT, RS, RD = a.ref_teacher, a.ref_student, a.ref_dataset
    ref = lambda cond="clean", pred=None: sel(cond, RD, RT, RS, pred)

    def end_policy(rs, key):
        v = [r["hist"][-1].get(key) for r in rs if r["hist"] and r["hist"][-1].get(key) is not None]
        return f"{np.mean(v):.3f}" if v else "–"

    # ============ T2 reward comparison
    T2 = Table("T2_reward_comparison", f"Reward design ({lab(RT)} → {lab(RS)}, clean teacher). The submitted reward "
               "(−loss) drives λ·m to zero, i.e. it switches distillation off.",
               ["Reward", "State", "Acc.", "ECE", "final λ·m", "final τ", "Δ vs KD"])
    kd_ref = ref(pred=is_kd)
    T2.add(["(KD, fixed)", "–", L.mean_std([L.acc(r) for r in kd_ref])[0], L.mean_std([r["summary"]["final_test_ece"] for r in kd_ref])[0],
            "0.900", "4.00", "–"])
    groups = defaultdict(list)
    for r in ref(pred=lambda x: x["method"] == "rukd" and x.get("policy_mode", "ppo") == "ppo"
                 and x.get("granularity") == "sample" and x.get("fix_m") is None and x.get("fix_tau") is None
                 and x.get("fix_lam") is None and x.get("warmup") == MAIN[7] and x.get("tau_min") == MAIN[8]
                 and x.get("tau_max") == MAIN[9]):
        x = r["args"]; groups[(x["reward"], x["state_features"], x.get("policy_lr"))].append(r)
    order = ["train_loss", "val_progress", "val_acc", "val_align", "label_align", "label_cos"]
    for (rw, sf, plr), rs in sorted(groups.items(), key=lambda kv: (order.index(kv[0][0]) if kv[0][0] in order else 9, kv[0][1])):
        T2.add([rw + (" (submitted)" if rw == "train_loss" else "") + (" ★" if is_main(rs[0]["args"]) else ""),
                sf.replace(",", ""), L.mean_std([L.acc(r) for r in rs])[0] + f" ({len(rs)})",
                L.mean_std([r["summary"]["final_test_ece"] for r in rs])[0], end_policy(rs, "lam_m"), end_policy(rs, "tau"),
                fmt_delta(paired(by_seed(rs), by_seed(kd_ref)))])
    main_rs = ref(pred=is_main)
    if main_rs and not any(is_main(rs[0]["args"]) for rs in groups.values()):
        x = main_rs[0]["args"]
        T2.add([f"{x['reward']} (gating, τ fixed = {x['fix_tau']:g}) ★", x["state_features"].replace(",", ""),
                L.mean_std([L.acc(r) for r in main_rs])[0] + f" ({len(main_rs)})",
                L.mean_std([r["summary"]["final_test_ece"] for r in main_rs])[0], end_policy(main_rs, "lam_m"),
                end_policy(main_rs, "tau"), fmt_delta(paired(by_seed(main_rs), by_seed(kd_ref)))])
    T2.notes.append("★ = configuration used for all other experiments.")
    T2.write(out)

    # ============ T3 unreliable teacher × methods (simpler alternatives)
    conds = ["clean", "tc0.1", "tc0.3", "tc0.5", "weak"]
    cond_lab = {"clean": "clean teacher", "tc0.1": "10% wrong", "tc0.3": "30% wrong", "tc0.5": "50% wrong",
                "weak": "weak teacher (20% data)"}
    methods = [("CE (no teacher)", is_ce), ("KD", is_kd), ("DKD", is_dkd),
               ("Entropy-weighted KD", lambda x: x["method"] == "ukd" and x["ukd_weighting"] == "entropy"),
               ("Confidence-threshold KD", lambda x: x["method"] == "ukd" and x["ukd_weighting"] == "threshold"),
               ("Gradient-agreement rule (no RL)", lambda x: x["method"] == "ukd" and x["ukd_weighting"] == "gradagree"),
               ("Random policy", lambda x: x["method"] == "rukd" and x.get("policy_mode") == "random"),
               ("RU-KD (ours)", is_main)]
    T3 = Table("T3_unreliable_teacher", f"Accuracy (%) with reliable and unreliable teachers ({lab(RT)} → {lab(RS)}). "
               "'x% wrong': a fixed x% of training samples receive a confidently wrong teacher output; "
               "'weak teacher': ResNet32×4 trained on 20% of the data.",
               ["Method"] + [cond_lab[c] for c in conds])
    curve = defaultdict(dict)
    for mname, pred in methods:
        row = [mname]
        for c in conds:
            rs = ref("clean", pred) if mname.startswith("CE") else \
                [r for r in runs if ep_ok(r["args"]) and L.condition(r["args"]) == c and r["args"]["dataset"] == RD
                 and r["args"]["arch"] == RS and pred(r["args"]) and
                 (c == "weak" or r["args"].get("teacher_arch") == RT)]
            m = L.mean_std([L.acc(r) for r in rs])
            row.append(f"{m[0]} ({m[3]})" if m[3] else "–")
            if m[1] is not None: curve[mname][c] = m[1]
        T3.add(row)
    T3.notes.append("CE does not use the teacher; it is repeated in every column as the no-distillation reference.")
    T3.write(out)

    # ============ T4 ablation
    T4 = Table("T4_ablation", f"Component interactions ({lab(RT)} → {lab(RS)}, clean teacher, same reward as RU-KD). "
               "✓ = controlled by the policy, – = fixed (m=1, τ=4, λ=0.9).",
               ["adaptive m", "adaptive τ", "adaptive λ", "state", "granularity", "Acc.", "Δ vs full RU-KD"])
    full = ref(pred=is_main)
    def same_but(x, allow):
        sx = dict(zip(["reward", "mode", "gran", "feat", "fm", "ft", "fl", "warm", "tmin", "tmax", "plr"], L.rukd_signature(x)))
        sm = dict(zip(sx.keys(), MAIN))
        return x["method"] == "rukd" and all(sx[k] == sm[k] for k in sx if k not in allow)
    abl = defaultdict(list)
    for r in ref(pred=lambda x: same_but(x, {"fm", "ft", "fl", "feat", "gran"})):
        x = r["args"]; abl[(x.get("fix_m") is None, x.get("fix_tau") is None, x.get("fix_lam") is None,
                           x["state_features"], x["granularity"])].append(r)
    abl[(False, False, False, "–", "–")] = kd_ref
    for k, rs in sorted(abl.items(), key=lambda kv: (-sum(kv[0][:3]), kv[0][3], kv[0][4])):
        T4.add(["✓" if k[0] else "–", "✓" if k[1] else "–", "✓" if k[2] else "–",
                k[3].replace(",", "") if k[3] != "–" else "– (KD)", k[4],
                L.mean_std([L.acc(r) for r in rs])[0] + f" ({len(rs)})", fmt_delta(paired(by_seed(rs), by_seed(full)))])
    T4.notes.append("m and λ act only through their product λ·m in the loss, so their individual effects are partly "
                    "confounded; the table reports this honestly.")
    T4.write(out)

    # ============ T5 sensitivity
    T5 = Table("T5_sensitivity", f"Sensitivity of RU-KD ({lab(RT)} → {lab(RS)}, clean teacher).",
               ["Setting", "Value", "Acc."])
    sens_w, sens_t = defaultdict(list), defaultdict(list)
    for r in ref(pred=lambda x: same_but(x, {"warm"})):
        sens_w[r["args"]["warmup"]].append(r)
    for r in ref(pred=lambda x: same_but(x, {"tmin", "tmax", "ft"})):
        x = r["args"]; sens_t[f"fixed {x['fix_tau']:g}" if x.get("fix_tau") is not None else f"[{x['tau_min']:g}, {x['tau_max']:g}]"].append(r)
    for k in sorted(sens_w):
        T5.add(["warm-up epochs", k, L.mean_std([L.acc(r) for r in sens_w[k]])[0] + f" ({len(sens_w[k])})"])
    for k in sorted(sens_t):
        T5.add(["temperature", k, L.mean_std([L.acc(r) for r in sens_t[k]])[0] + f" ({len(sens_t[k])})"])
    T5.write(out)

    # ============ T6 robustness
    T6 = Table("T6_robustness", "Robustness and calibration. mCA = mean accuracy over the 15 CIFAR-100-C corruptions × "
               "5 severities; ECE with 15 bins.", ["Teacher → Student", "Method", "Clean acc.", "Clean ECE",
                                                   "mCA (C-100-C)", "ECE (C-100-C)", "20% label noise", "40% label noise", "long tail (ρ=100)"])
    for ds, t, s, lr in [p for p in pairs if p[0] == "cifar100"]:
        for mname, pred in [("CE", is_ce), ("KD", is_kd), ("DKD", is_dkd), ("RU-KD", is_main)]:
            rs = sel(dataset=ds, teacher=t, student=s, pred=pred, lr=lr) if mname != "CE" else sel(dataset=ds, student=s, pred=pred, lr=lr)
            rob = [r["rob"] for r in rs if r["rob"]]
            extra = []
            for c in ["noise0.2", "noise0.4", "lt100"]:
                rc = sel(c, ds, t, s, pred, lr) if mname != "CE" else []
                m = L.mean_std([L.acc(r) for r in rc]); extra.append(f"{m[0]} ({m[3]})" if m[3] else "–")
            T6.add([f"{lab(t)} → {lab(s)}", mname, L.mean_std([L.acc(r) for r in rs])[0],
                    L.mean_std([r["summary"]["final_test_ece"] for r in rs])[0],
                    L.mean_std([x["mCA"] for x in rob])[0], L.mean_std([x["mECE_corrupt"] for x in rob])[0]] + extra)
    T6.write(out)

    # ============ T7 scalability
    T7 = Table("T7_scalability", "Scalability with training-set size and student capacity (accuracy, %).",
               ["Setting", "Value", "KD", "RU-KD", "Δ"])
    fr_curve = defaultdict(dict)
    for f in [0.1, 0.25, 0.5, 1.0]:
        c = "clean" if f == 1.0 else f"frac{f:g}"
        kd_r, ru_r = ref(c, is_kd), ref(c, is_main)
        mk, mr = L.mean_std([L.acc(r) for r in kd_r]), L.mean_std([L.acc(r) for r in ru_r])
        if mk[3] or mr[3]:
            T7.add(["fraction of training data", f"{int(f*100)}%", mk[0], mr[0], fmt_delta(paired(by_seed(ru_r), by_seed(kd_r)))])
            if mk[1] is not None: fr_curve["KD"][f] = mk[1]
            if mr[1] is not None: fr_curve["RU-KD"][f] = mr[1]
    for s in ["wrn_16_1", "wrn_16_2", "wrn_40_1"]:
        kd_r, ru_r = sel("clean", "cifar100", "wrn_40_2", s, is_kd), sel("clean", "cifar100", "wrn_40_2", s, is_main)
        if kd_r or ru_r:
            T7.add(["student (teacher WRN-40-2)", lab(s), L.mean_std([L.acc(r) for r in kd_r])[0],
                    L.mean_std([L.acc(r) for r in ru_r])[0], fmt_delta(paired(by_seed(ru_r), by_seed(kd_r)))])
    T7.write(out)

    # ============ T8 cost
    T8 = Table("T8_cost", "Training cost per epoch measured in isolation (one job on one A100, --profile), and model "
               "size. Inference cost of every distilled student equals that of the plain student: the analyzer and "
               "the policy are discarded after training.",
               ["Dataset / pair", "Method", "s/epoch", "teacher fwd", "student fwd+bwd", "analyzer+policy", "reward",
                "PPO update", "peak mem (MB)", "student params / FLOPs", "policy params"])
    for r in sorted(prof_runs, key=lambda r: (r["args"]["dataset"], r["args"]["arch"], r["args"]["method"])):
        x, s = r["args"], r["summary"]; pf = s.get("profile_sec_per_epoch", {})
        g = lambda k: f"{pf.get('t_' + k, 0):.1f}" if pf.get("t_" + k) else "–"
        fl = s.get("student_flops")
        T8.add([f"{DS_LABEL.get(x['dataset'], x['dataset'])} {lab(x.get('teacher_arch') or '')}→{lab(x['arch'])}",
                L.method_label(x), f"{s['mean_epoch_sec']:.1f}", g("teacher_fwd"), g("student_fwd_bwd"),
                g("analyzer_policy"), g("reward_eval"), g("ppo_update"),
                f"{s['peak_gpu_mem_MB']:.0f}" if s.get("peak_gpu_mem_MB") else "–",
                f"{s['student_params']/1e6:.2f}M / {fl/1e6:.0f}M" if fl else f"{s['student_params']/1e6:.2f}M",
                str(s.get("policy_params", "–"))])
    if not prof_runs:
        T8.notes.append("Run the tier8_profile queue (ROOT/profile) to fill this table.")
    T8.notes.append("FLOPs counted with torch.utils.flop_counter (1 multiply-add = 2 FLOPs).")
    T8.write(out)

    # ============ figures
    if plt is not None:
        # F1 reward collapse
        NICE = {"train_loss": "Training loss", "val_progress": "Validation progress", "val_align": "Validation alignment",
                "label_cos": "Label cosine", "label_align": "Label alignment", "val_acc": "Validation accuracy"}
        STY = {"train_loss": ("#d62728", "-"), "val_progress": ("#9467bd", "-"), "val_align": ("#8c564b", "-"),
               "label_cos": ("#ff7f0e", "-"), "label_align": ("#1f77b4", "-")}
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        curves = [(NICE.get(rw, rw) + " (learned τ)", rw, rs) for (rw, sf, plr), rs in
                  sorted(groups.items(), key=lambda kv: order.index(kv[0][0]) if kv[0][0] in order else 9)]
        if main_rs: curves.append(("Label alignment, τ = 4 (ours)", "main", main_rs))
        for name, rw, rs in curves:
            H = [[h.get("lam_m", np.nan) for h in r["hist"]] for r in rs]
            T_ = [[h.get("tau", np.nan) for h in r["hist"]] for r in rs]
            n = min(len(h) for h in H); e = np.arange(1, n + 1)
            c, ls = STY.get(rw, ("black", "--"))
            lw = 2.4 if rw == "main" else 1.4
            ax[0].plot(e, np.nanmean([h[:n] for h in H], 0), color=c, ls=ls, lw=lw, label=name)
            if rw != "main": ax[1].plot(e, np.nanmean([t[:n] for t in T_], 0), color=c, ls=ls, lw=lw)
        ax[1].axhline(4.0, color="black", ls="--", lw=2.0)
        ax[0].set_ylabel("mean distillation weight λ·m"); ax[1].set_ylabel("mean temperature τ")
        ax[0].set_ylim(-0.03, 1.05)
        for x_ in ax: x_.set_xlabel("epoch")
        if curves: ax[0].legend(fontsize=7.5, loc="center right")
        fig.tight_layout(); fig.savefig(os.path.join(out, "F1_reward_collapse.png"), dpi=220); plt.close(fig)
        # F2 corruption detection
        det = [(r, L.corruption_stats(r["dir"])) for r in runs if r["args"]["method"] == "rukd" and L.condition(r["args"]).startswith("tc")]
        det = [(r, s) for r, s in det if s]
        if det:
            # paper figure: main configuration only, mean ± std over seeds per corruption level
            mains = [(r, st) for r, st in det if is_main(r["args"])]
            if not mains: mains = det
            byc = {}
            for r, st in mains: byc.setdefault(L.condition(r["args"]), []).append(st)
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
            for c in sorted(byc):
                sts = byc[c]; n = min(len(s_) for s_ in sts); e = [d["epoch"] for d in sts[0][:n]]
                frac = c.replace("tc", "")
                def ms_(k): a = np.array([[d[k] for d in s_[:n]] for s_ in sts]); return a.mean(0), a.std(0)
                mc, sc = ms_("lm_clean"); mw, sw = ms_("lm_corrupt"); ma, sa = ms_("auroc")
                l0, = ax[0].plot(e, mc, "-o", ms=3, label=f"{int(float(frac)*100)}% wrong: correct outputs")
                ax[0].fill_between(e, mc - sc, mc + sc, color=l0.get_color(), alpha=0.15)
                ax[0].plot(e, mw, "--o", ms=3, color=l0.get_color(), label=f"{int(float(frac)*100)}% wrong: wrong outputs")
                ax[0].fill_between(e, mw - sw, mw + sw, color=l0.get_color(), alpha=0.15)
                ax[1].plot(e, ma, "-o", ms=3, color=l0.get_color(), label=f"{int(float(frac)*100)}% wrong (n={len(sts)})")
                ax[1].fill_between(e, ma - sa, ma + sa, color=l0.get_color(), alpha=0.15)
            ax[0].set_ylabel("mean distillation weight λ·m"); ax[1].set_ylabel("AUROC (low λ·m flags wrong outputs)")
            ax[1].axhline(0.5, color="gray", lw=0.6, ls=":"); ax[0].set_ylim(-0.02, 1.05); ax[1].set_ylim(0.4, 1.02)
            for x_ in ax: x_.set_xlabel("epoch")
            ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
            fig.tight_layout(); fig.savefig(os.path.join(out, "F2_corruption_detection.png"), dpi=220)
            plt.close(fig)
            with open(os.path.join(out, "F2_corruption_detection.csv"), "w") as f:
                f.write("run,epoch,lm_correct,lm_wrong,tau_correct,tau_wrong,frac_off_wrong,frac_off_correct,auroc\n")
                for r, st in det:
                    for d in st:
                        f.write(f"{r['name']},{d['epoch']},{d['lm_clean']:.4f},{d['lm_corrupt']:.4f},{d['tau_clean']:.3f},"
                                f"{d['tau_corrupt']:.3f},{d['frac_off_corrupt']:.3f},{d['frac_off_clean']:.3f},{d['auroc']:.3f}\n")
        # F3 policy vs uncertainty (main run, clean, seed 0)
        m0 = [r for r in full if r["args"]["seed"] == 0]
        files = sorted(glob.glob(os.path.join(m0[0]["dir"], "probe_ep*.npy"))) if m0 else []
        if files:
            fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
            for f in files:
                P = np.load(f); ep = int(f[-7:-4]) + 1; H = P[:, 0]
                qs = np.quantile(H, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(qs, H, side="right") - 1, 0, 9)
                cx = [H[idx == k].mean() for k in range(10) if np.any(idx == k)]
                for j, (col, nm) in enumerate([(3, "m"), (4, "τ"), (5, "λ")]):
                    ax[j].plot(cx, [P[idx == k, col].mean() for k in range(10) if np.any(idx == k)], "-o", ms=3, label=f"epoch {ep}")
                    ax[j].set_xlabel("teacher normalised entropy (decile)"); ax[j].set_ylabel(nm)
            ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(out, "F3_policy_vs_uncertainty.png"), dpi=220)
            plt.close(fig)
        # F4 unreliable curve
        xs = {"clean": 0.0, "tc0.1": 0.1, "tc0.3": 0.3, "tc0.5": 0.5}
        if any(len(v) > 1 for v in curve.values()):
            fig = plt.figure(figsize=(5.5, 3.8))
            for mname, d in curve.items():
                pts = sorted((xs[c], v) for c, v in d.items() if c in xs)
                if len(pts) > 1:
                    plt.plot(*zip(*pts), "-o", ms=4, label=mname)
            plt.xlabel("fraction of wrong teacher outputs"); plt.ylabel("test accuracy (%)"); plt.legend(fontsize=6)
            plt.tight_layout(); plt.savefig(os.path.join(out, "F4_unreliable_curve.png"), dpi=220); plt.close()
        # F5 sensitivity
        if sens_w:
            fig = plt.figure(figsize=(4.5, 3.4)); k = sorted(sens_w)
            mu = [np.mean([L.acc(r) for r in sens_w[w]]) for w in k]
            sd = [np.std([L.acc(r) for r in sens_w[w]]) for w in k]
            plt.errorbar(k, mu, yerr=sd, fmt="-o", capsize=3); plt.xlabel("warm-up epochs"); plt.ylabel("test accuracy (%)")
            plt.tight_layout(); plt.savefig(os.path.join(out, "F5_sensitivity.png"), dpi=220); plt.close()
        # F6 scalability
        if any(len(v) > 1 for v in fr_curve.values()):
            fig = plt.figure(figsize=(4.5, 3.4))
            for m_, d in fr_curve.items():
                pts = sorted(d.items()); plt.plot([p[0] * 100 for p in pts], [p[1] for p in pts], "-o", label=m_)
            plt.xscale("log"); plt.xlabel("% of training data"); plt.ylabel("test accuracy (%)"); plt.legend()
            plt.tight_layout(); plt.savefig(os.path.join(out, "F6_scalability.png"), dpi=220); plt.close()

    # ============ map + automatic caveats
    if any(r["args"]["dataset"] == "imagenet100" for r in runs) and not any(
            is_main(r["args"]) for r in runs if r["args"]["dataset"] == "imagenet100"):
        caveats.append("No finished RU-KD run on ImageNet-100 yet.")
    n_main = len(full)
    if n_main < 3:
        caveats.append(f"Main RU-KD configuration has only {n_main} seed(s) on the reference pair.")
    lines = ["# Paper artifacts: what answers which reviewer comment", "", f"Main RU-KD configuration: `{main_flags}`", "",
             "| Artifact | Answers |", "|---|---|",
             "| T1_main_results, T1b_literature | AE, R2.3 (one protocol, tables generated from logs), R2.5 (seeds, p-values), R3j (fair baselines) |",
             "| T2_reward_comparison, F1_reward_collapse | R2.2, R3a (the −loss reward switches KD off; alternative rewards) |",
             "| T3_unreliable_teacher, F4_unreliable_curve | R2.4 (RL vs simpler adaptive/uncertainty methods), R3b (robustness) |",
             "| T4_ablation | R3e (multi-component removal, interactions) |",
             "| F2_corruption_detection, F3_policy_vs_uncertainty | R3f (what the policy learns, across training stages and uncertainty) |",
             "| T5_sensitivity, F5_sensitivity | R3g (warm-up), R3i (temperature range) |",
             "| T6_robustness | R3b (corruptions, label noise, long tail), calibration claim in the abstract |",
             "| T7_scalability, F6_scalability | R1.6 (dataset size, model scale) |",
             "| T8_cost | R1.4, R1.5, R2.5, R3c (training time, memory, component overhead; inference = plain student) |",
             "", "## Caveats detected automatically", ""] + [f"- {c}" for c in caveats or ["none"]]
    open(os.path.join(out, "ARTIFACTS.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", len(glob.glob(os.path.join(out, "*"))), "files to", out)
    for c in caveats:
        print("CAVEAT:", c)


if __name__ == "__main__":
    main()
