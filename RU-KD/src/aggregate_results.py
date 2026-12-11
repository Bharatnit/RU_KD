#!/usr/bin/env python
"""
Collect all finished runs into paper-ready tables and figures.

    python aggregate_results.py --runs_dir runs --out results

Produces in --out:
  results_table.csv / .md / .tex   mean ± std over seeds (final-epoch test acc, ECE, NLL,
                                   train hours, sec/epoch, peak GPU memory, robustness mCA)
  paired_tests.csv                 RU-KD vs each baseline, paired over shared seeds
                                   (paired t-test + Wilcoxon + mean difference with 95% CI)
  fig_lam_m_by_reward.png          lambda*m trajectory per reward (reward-hacking evidence, R2.2/R3a)
  fig_policy_vs_entropy_*.png      m, tau, lambda vs teacher-entropy decile, per training stage (R3f)
  fig_policy_hist_*.png            distributions of m, tau, lambda at probed epochs (R3f)
  fig_policy_correct_wrong.csv     mean actions when the teacher is right vs wrong (R3f)
Only FINAL-epoch test accuracy is reported (the test set is never used for selection).
"""
import argparse, glob, json, os, re
from collections import defaultdict
import numpy as np

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None
try:
    from scipy import stats
except Exception:  # pragma: no cover
    stats = None


def group_key(run):
    return re.sub(r"_s\d+$", "", run)


def seed_of(run):
    m = re.search(r"_s(\d+)$", run)
    return int(m.group(1)) if m else 0


def pm(x, d=2):
    x = np.asarray(x, float)
    if len(x) == 0: return "-"
    if len(x) == 1: return f"{x[0]:.{d}f}"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def load_runs(runs_dir):
    runs = {}
    for f in glob.glob(os.path.join(runs_dir, "*", "summary.json")):
        d = os.path.dirname(f); name = os.path.basename(d)
        s = json.load(open(f))
        rob = os.path.join(d, "robustness.json")
        if os.path.exists(rob):
            s["robustness"] = json.load(open(rob))
        s["_dir"] = d
        runs[name] = s
    return runs


def tables(runs, out):
    groups = defaultdict(list)
    for name, s in runs.items():
        groups[group_key(name)].append((seed_of(name), s))
    rows = []
    for g, lst in sorted(groups.items()):
        lst.sort()
        col = lambda k: [s.get(k) for _, s in lst if s.get(k) is not None]
        mca = [s["robustness"]["mCA"] for _, s in lst if "robustness" in s]
        rows.append({
            "config": g, "n_seeds": len(lst), "seeds": ",".join(str(x) for x, _ in lst),
            "test_acc": pm(col("final_test_acc")), "test_ece": pm(col("final_test_ece")),
            "test_nll": pm(col("final_test_nll"), 3), "acc_at_best_val": pm(col("test_acc_at_best_val")),
            "teacher_acc": pm([s["teacher_test"]["acc"] for _, s in lst if "teacher_test" in s]),
            "teacher_meanH": pm([s["teacher_test"]["mean_norm_entropy"] for _, s in lst if "teacher_test" in s], 3),
            "hours": pm(col("total_train_hours")), "sec_per_epoch": pm(col("mean_epoch_sec"), 1),
            "peak_mem_MB": pm(col("peak_gpu_mem_MB"), 0), "student_params_M": pm(
                [s["student_params"] / 1e6 for _, s in lst], 3),
            "policy_params": pm(col("policy_params"), 0), "mCA": pm(mca)})
    keys = list(rows[0].keys()) if rows else []
    with open(os.path.join(out, "results_table.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows: f.write(",".join(f'"{r[k]}"' for k in keys) + "\n")
    with open(os.path.join(out, "results_table.md"), "w") as f:
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows: f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")
    with open(os.path.join(out, "results_table.tex"), "w") as f:
        f.write("% config & seeds & test acc & ECE & h/run & s/epoch & peak MB\n")
        for r in rows:
            f.write(f"{r['config'].replace('_', ' ')} & {r['n_seeds']} & {r['test_acc']} & {r['test_ece']} & "
                    f"{r['hours']} & {r['sec_per_epoch']} & {r['peak_mem_MB']} \\\\\n".replace("±", "$\\pm$"))
    print(f"wrote {len(rows)} configurations")
    return groups


def paired_tests(groups, out, ref_suffix):
    """RU-KD main configuration vs every other configuration of the same pair, paired by seed."""
    lines = ["reference,baseline,n_pairs,mean_diff,ci95_low,ci95_high,t_p,wilcoxon_p"]
    for g, lst in groups.items():
        if not g.endswith("_rukd_" + ref_suffix):
            continue
        prefix = g[: -len("_rukd_" + ref_suffix)]
        ref = {sd: s["final_test_acc"] for sd, s in lst}
        for g2, lst2 in groups.items():
            if g2 == g or not g2.startswith(prefix + "_"):
                continue
            base = {sd: s["final_test_acc"] for sd, s in lst2}
            common = sorted(set(ref) & set(base))
            if len(common) < 2:
                continue
            d = np.array([ref[c] - base[c] for c in common])
            se = d.std(ddof=1) / np.sqrt(len(d))
            tcrit = stats.t.ppf(0.975, len(d) - 1) if stats else 2.0
            tp = stats.ttest_rel([ref[c] for c in common], [base[c] for c in common]).pvalue if stats else np.nan
            try:
                wp = stats.wilcoxon(d).pvalue if stats and len(d) >= 5 else np.nan
            except ValueError:
                wp = np.nan
            lines.append(f"{g},{g2},{len(d)},{d.mean():.3f},{d.mean()-tcrit*se:.3f},{d.mean()+tcrit*se:.3f},"
                         f"{tp:.4f},{wp:.4f}")
    open(os.path.join(out, "paired_tests.csv"), "w").write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)-1} paired comparisons (use >=3 seeds; >=5 recommended)")


def reward_figure(runs, out):
    if plt is None: return
    curves = defaultdict(list)
    for name, s in runs.items():
        if "_rukd_" not in name: continue
        h = json.load(open(os.path.join(s["_dir"], "history.json")))
        lm = [r.get("lam_m", np.nan) for r in h]
        if np.all(np.isnan(lm)): continue
        curves[group_key(name)].append(lm)
    if not curves: return
    pairs = defaultdict(dict)
    for g, cs in curves.items():
        prefix = g.split("_rukd_")[0]
        pairs[prefix][g.split("_rukd_")[1]] = cs
    for prefix, d in pairs.items():
        plt.figure(figsize=(6, 4))
        for lab, cs in sorted(d.items()):
            L = min(len(c) for c in cs); A = np.array([c[:L] for c in cs])
            mu = np.nanmean(A, 0); x = np.arange(1, L + 1)
            plt.plot(x, mu, label=lab.replace("_", " "))
            if len(cs) > 1:
                sd = np.nanstd(A, 0); plt.fill_between(x, mu - sd, mu + sd, alpha=0.2)
        plt.xlabel("epoch"); plt.ylabel(r"mean $\lambda\cdot m$"); plt.title(prefix.replace("_", " "))
        plt.legend(fontsize=6); plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_lam_m_by_reward_{prefix}.png"), dpi=200); plt.close()


def policy_figures(runs, out):
    if plt is None: return
    rows = ["run,epoch,teacher_correct,n,mean_m,mean_tau,mean_lam,mean_lam_m"]
    for name, s in runs.items():
        files = sorted(glob.glob(os.path.join(s["_dir"], "probe_ep*.npy")))
        if not files or "_s0" not in name[-4:]:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        fig2, axes2 = plt.subplots(1, 3, figsize=(13, 3.6))
        for f in files:
            ep = int(re.search(r"ep(\d+)", f).group(1))
            P = np.load(f)  # cols: H_norm, margin, teacher_correct, m, tau, lam
            H = P[:, 0]
            qs = np.quantile(H, np.linspace(0, 1, 11))
            idx = np.clip(np.searchsorted(qs, H, side="right") - 1, 0, 9)
            centers = [H[idx == k].mean() if np.any(idx == k) else np.nan for k in range(10)]
            for j, (col, lab) in enumerate([(3, "m"), (4, r"$\tau$"), (5, r"$\lambda$")]):
                means = [P[idx == k, col].mean() if np.any(idx == k) else np.nan for k in range(10)]
                axes[j].plot(centers, means, marker="o", ms=3, label=f"epoch {ep+1}")
                axes[j].set_xlabel("teacher normalised entropy (decile mean)"); axes[j].set_ylabel(lab)
                axes2[j].hist(P[:, col], bins=40, histtype="step", density=True, label=f"epoch {ep+1}")
                axes2[j].set_xlabel(lab)
            for c in (0, 1):
                k = P[:, 2] == c
                if k.any():
                    rows.append(f"{name},{ep+1},{c},{k.sum()},{P[k,3].mean():.4f},{P[k,4].mean():.4f},"
                                f"{P[k,5].mean():.4f},{(P[k,3]*P[k,5]).mean():.4f}")
        axes[0].legend(fontsize=7); axes2[0].legend(fontsize=7)
        fig.suptitle(name, fontsize=8); fig2.suptitle(name, fontsize=8)
        fig.tight_layout(); fig2.tight_layout()
        fig.savefig(os.path.join(out, f"fig_policy_vs_entropy_{name}.png"), dpi=200)
        fig2.savefig(os.path.join(out, f"fig_policy_hist_{name}.png"), dpi=200)
        plt.close(fig); plt.close(fig2)
    open(os.path.join(out, "fig_policy_correct_wrong.csv"), "w").write("\n".join(rows) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--ref_suffix", default="label_align_ppo_sample_w5_t2-6_sHMVSKEP",
                   help="run-name suffix of the main RU-KD configuration")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.runs_dir)
    if not runs:
        print("no finished runs found"); return
    groups = tables(runs, a.out)
    paired_tests(groups, a.out, a.ref_suffix)
    reward_figure(runs, a.out)
    policy_figures(runs, a.out)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
