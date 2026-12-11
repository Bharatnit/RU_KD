"""
Shared helpers: load finished runs and classify them from their args.json
(robust to run-name changes). Used by pilot3_decision.py and make_paper_artifacts.py.
"""
import glob, json, os, re
import numpy as np


def load_runs(runs_dir, finished_only=True):
    out = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        if not os.path.isdir(d) or "_OLD" in d or not os.path.exists(os.path.join(d, "args.json")):
            continue
        has_sum = os.path.exists(os.path.join(d, "summary.json"))
        if finished_only and not has_sum:
            continue
        r = {"name": os.path.basename(d), "dir": d, "args": json.load(open(os.path.join(d, "args.json")))}
        r["summary"] = json.load(open(os.path.join(d, "summary.json"))) if has_sum else None
        h = os.path.join(d, "history.json")
        r["hist"] = json.load(open(h)) if os.path.exists(h) else []
        rb = os.path.join(d, "robustness.json")
        r["rob"] = json.load(open(rb)) if os.path.exists(rb) else None
        out.append(r)
    return out


def acc(r):
    return r["summary"]["final_test_acc"] if r["summary"] else None


def condition(a):
    if a.get("teacher_ckpt") and "frac" in os.path.basename(os.path.dirname(a["teacher_ckpt"] or "")):
        return "weak"
    if a.get("teacher_corrupt", 0):
        return f"tc{a['teacher_corrupt']:g}"
    if a.get("label_noise", 0):
        return f"noise{a['label_noise']:g}"
    if a.get("imbalance_ratio", 1) > 1:
        return f"lt{a['imbalance_ratio']:g}"
    if a.get("train_fraction", 1) < 1:
        return f"frac{a['train_fraction']:g}"
    return "clean"


def pair_key(a):
    return f"{a['dataset']}|{a.get('teacher_arch') or '-'}|{a['arch']}"


def student_key(a):
    return f"{a['dataset']}|{a['arch']}"


def is_default_protocol(a, epochs=None):
    ep_ok = (a["epochs"] == epochs) if epochs else (a["epochs"] == (40 if a["dataset"] == "imagenet100" else 100))
    return ep_ok and not a.get("profile", False)


def rukd_signature(a):
    """Everything that defines an RU-KD variant (besides seed/data)."""
    return (a.get("reward"), a.get("policy_mode", "ppo"), a.get("granularity", "sample"), a.get("state_features"),
            a.get("fix_m"), a.get("fix_tau"), a.get("fix_lam"), a.get("warmup"), a.get("tau_min"), a.get("tau_max"),
            round(a.get("policy_lr", 3e-4), 8))


def method_label(a):
    m = a["method"]
    if m == "kd":
        return "KD" if a.get("kd_ce_w", 1.0) == 1.0 else "KD (0.1/0.9)"
    if m == "dkd":
        return "DKD"
    if m == "ce":
        return "CE"
    if m == "ukd":
        return {"entropy": "Entropy-weighted KD", "margin": "Margin-weighted KD",
                "threshold": "Confidence-threshold KD", "gradagree": "Gradient-agreement rule"}[a["ukd_weighting"]]
    lab = f"RU-KD [{a['reward']}]"
    if a.get("policy_mode") == "random":
        lab = "Random policy"
    return lab


def mean_std(xs, d=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–", None, None, 0
    x = np.asarray(xs, float)
    if len(x) == 1:
        return f"{x[0]:.{d}f}", float(x[0]), None, 1
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}", float(x.mean()), float(x.std(ddof=1)), len(x)


def main_signature_from_flags(flags, R):
    """Parse the RUKD_MAIN flag string into the same signature tuple."""
    a = vars(R.get_args(["--dataset", "fake", "--arch", "x", "--method", "rukd"] + flags.split()))
    return rukd_signature(a)


def corruption_stats(run_dir, epoch=None):
    """lambda*m and tau for corrupted vs clean samples from the probe files; AUROC of 1 - lambda*m."""
    files = sorted(glob.glob(os.path.join(run_dir, "probe_ep*.npy")))
    res = []
    for f in files:
        P = np.load(f)
        if P.shape[1] < 7 or not P[:, 6].any():
            continue
        ep = int(re.search(r"ep(\d+)", f).group(1)) + 1
        c = P[:, 6] == 1
        lm = P[:, 3] * P[:, 5]
        s = -lm; y = c.astype(int)
        order = np.argsort(s, kind="mergesort"); rk = np.empty(len(s)); rk[order] = np.arange(1, len(s) + 1)
        auc = (rk[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))
        res.append({"epoch": ep, "lm_corrupt": float(lm[c].mean()), "lm_clean": float(lm[~c].mean()),
                    "tau_corrupt": float(P[c, 4].mean()), "tau_clean": float(P[~c, 4].mean()),
                    "frac_off_corrupt": float((lm[c] < 0.5).mean()), "frac_off_clean": float((lm[~c] < 0.5).mean()),
                    "auroc": float(auc)})
    return res
