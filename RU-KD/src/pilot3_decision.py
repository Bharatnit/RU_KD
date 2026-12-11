#!/usr/bin/env python
"""
Read the pilot-3 runs and recommend the final RU-KD configuration and the MobileNetV2 lr.

    python pilot3_decision.py --root ./work

Prints a comparison table and writes ROOT/decision.json with RUKD_MAIN, MBV2_LR, MBV2_FP32
and the reasoning. The rules are the ones in RESULTS_ANALYSIS_19Nov.md; check them with your
supervisor before launching the final queue.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runlib as L

G8 = "--state_features H,M,V,S,K,E,G,P --policy_lr 1e-3"
CANDIDATES = {
    "label_cos": f"--reward label_cos {G8}",
    "gating_fixed_tau": f"--reward label_align {G8} --fix_tau 4.0",
    "label_align": f"--reward label_align {G8}",
    "val_align": f"--reward val_align {G8}",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--tol", type=float, default=0.3, help="how far below the rule RU-KD may be and still count as on par")
    a = p.parse_args()
    runs = [r for r in L.load_runs(os.path.join(a.root, "runs"))
            if r["args"]["dataset"] == "cifar100" and r["args"]["arch"] == "resnet8x4"]

    def pick(cond, method, ukd=None, reward=None, fix_tau=None, feats=None, seeds=None):
        out = []
        for r in runs:
            x = r["args"]
            if L.condition(x) != cond or x["method"] != method or x["epochs"] != 100:
                continue
            if method == "kd" and x.get("kd_ce_w", 1.0) != 1.0:
                continue
            if ukd and x.get("ukd_weighting") != ukd:
                continue
            if method == "rukd":
                if x.get("reward") != reward or x.get("policy_mode", "ppo") != "ppo" or x.get("granularity") != "sample":
                    continue
                if (x.get("fix_tau") is None) != (fix_tau is None) or x.get("fix_m") is not None or x.get("fix_lam") is not None:
                    continue
                if feats and x.get("state_features") != feats:
                    continue
                if x.get("warmup") != 5 or x.get("tau_min") != 2.0 or x.get("tau_max") != 6.0:
                    continue
            if seeds is not None and x["seed"] not in seeds:
                continue
            out.append(L.acc(r))
        return out

    F8 = "H,M,V,S,K,E,G,P"
    rows = []
    T = {}
    for cond in ["clean", "tc0.3", "weak"]:
        T[cond] = {
            "KD": pick(cond, "kd"), "DKD": pick(cond, "dkd"),
            "Gradient-agreement rule": pick(cond, "ukd", ukd="gradagree"),
            "Confidence-threshold KD": pick(cond, "ukd", ukd="threshold"),
            "RU-KD label_cos": pick(cond, "rukd", reward="label_cos", feats=F8),
            "RU-KD gating, tau=4": pick(cond, "rukd", reward="label_align", fix_tau=4.0, feats=F8),
            "RU-KD label_align": pick(cond, "rukd", reward="label_align", feats=F8),
            "RU-KD val_align": pick(cond, "rukd", reward="val_align", feats=F8),
        }
    T["clean"]["CE (no teacher)"] = [L.acc(r) for r in L.load_runs(os.path.join(a.root, "runs"))
                                     if r["args"]["dataset"] == "cifar100" and r["args"]["arch"] == "resnet8x4"
                                     and r["args"]["method"] == "ce" and L.condition(r["args"]) == "clean"]
    meth = sorted({m for c in T.values() for m in c})
    print(f"\n{'method':28s} | {'clean teacher':>16s} | {'30% wrong teacher':>18s} | {'weak teacher':>14s}")
    print("-" * 86)
    for m in meth:
        cells = []
        for cond in ["clean", "tc0.3", "weak"]:
            s, mu, sd, n = L.mean_std(T[cond].get(m, []))
            cells.append(f"{s} (n={n})" if n else "–")
        print(f"{m:28s} | {cells[0]:>16s} | {cells[1]:>18s} | {cells[2]:>14s}")

    def mu(cond, m):
        v = [x for x in T[cond].get(m, []) if x is not None]
        return float(np.mean(v)) if v else None

    rule_tc, rule_weak, kd_clean = mu("tc0.3", "Gradient-agreement rule"), mu("weak", "Gradient-agreement rule"), mu("clean", "KD")
    why, choice = [], None
    for cand, label in [("label_cos", "RU-KD label_cos"), ("gating_fixed_tau", "RU-KD gating, tau=4")]:
        tc, wk, cl = mu("tc0.3", label), mu("weak", label), mu("clean", label)
        ok_tc = tc is not None and rule_tc is not None and tc >= rule_tc - a.tol
        ok_wk = wk is None or rule_weak is None or wk >= rule_weak - a.tol
        ok_cl = cl is None or kd_clean is None or cl >= kd_clean - 0.5
        why.append(f"{label}: corrupted {tc} vs rule {rule_tc} -> {ok_tc}; weak {wk} vs rule {rule_weak} -> {ok_wk}; "
                   f"clean {cl} vs KD {kd_clean} -> {ok_cl}")
        if choice is None and ok_tc and ok_wk and ok_cl:
            choice = cand
    missing = [lab for lab in ("RU-KD label_cos", "RU-KD gating, tau=4", "Gradient-agreement rule")
               if mu("tc0.3", lab) is None] + (["weak-teacher runs"] if mu("weak", "KD") is None else [])
    if missing:
        print("\nNOT READY: pilot-3 results still missing for: " + ", ".join(missing) +
              ".\nWait until all pilot-3 runs are DONE (python queue_progress.py --root ROOT pilot3), then rerun.")
        return
    if choice:
        verdict = (f"RU-KD ({choice}) is on par with or better than the non-RL rule under unreliable teachers "
                   f"and close to KD with a clean teacher -> keep RU-KD as the method (outcome A/B).")
    else:
        verdict = ("The non-RL gradient-agreement rule beats every RU-KD variant (outcome C). Discuss with your "
                   "supervisor before launching: the paper's central claim must change. The queue below uses the "
                   "best RU-KD variant so the comparison is complete, but do not present RL as the winner.")
        best = max([("label_cos", mu("tc0.3", "RU-KD label_cos")), ("gating_fixed_tau", mu("tc0.3", "RU-KD gating, tau=4"))],
                   key=lambda t: -1e9 if t[1] is None else t[1])
        choice = best[0]

    # MobileNetV2 lr / precision check
    mb = {}
    for r in L.load_runs(os.path.join(a.root, "runs")):
        x = r["args"]
        if x["dataset"] == "cifar100" and x["arch"] == "MobileNetV2" and x["method"] == "ce" and x["seed"] == 0:
            mb[(x["lr"], bool(x.get("no_amp")))] = L.acc(r)
    print("\nMobileNetV2 CE check:", {f"lr={k[0]}{' fp32' if k[1] else ' bf16'}": v for k, v in sorted(mb.items())})
    bf = {lr: v for (lr, fp), v in mb.items() if not fp and lr in (0.02, 0.05)}
    mbv2_lr = max(bf, key=bf.get) if bf else 0.02
    fp32 = (0.02, True) in mb and (0.02, False) in mb and mb[(0.02, True)] > mb[(0.02, False)] + 1.0
    if not bf:
        print("  (MobileNetV2 runs not finished yet - default lr 0.02)")

    dec = {"RUKD_MAIN": CANDIDATES[choice], "choice": choice, "verdict": verdict, "checks": why,
           "MBV2_LR": mbv2_lr, "MBV2_FP32": bool(fp32), "table": {c: {m: v for m, v in d.items()} for c, d in T.items()},
           "mbv2_check": {f"{k[0]}_{'fp32' if k[1] else 'bf16'}": v for k, v in mb.items()}}
    json.dump(dec, open(os.path.join(a.root, "decision.json"), "w"), indent=1)
    print("\n" + "\n".join(why))
    print("\nVERDICT:", verdict)
    print(f"\nRUKD_MAIN = \"{dec['RUKD_MAIN']}\"\nMBV2_LR   = {mbv2_lr}\nMBV2_FP32 = {fp32}")
    print(f"(saved to {os.path.join(a.root, 'decision.json')})")


if __name__ == "__main__":
    main()
