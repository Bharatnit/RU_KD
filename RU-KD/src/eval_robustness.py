#!/usr/bin/env python
"""
Robustness / calibration evaluation of finished runs (no training needed).

CIFAR-10-C / CIFAR-100-C (Hendrycks & Dietterich, ICLR 2019): 15 corruptions x 5 severities.
Download once in Colab:
    wget -q https://zenodo.org/record/3555552/files/CIFAR-100-C.tar && tar -xf CIFAR-100-C.tar
    wget -q https://zenodo.org/record/2535967/files/CIFAR-10-C.tar  && tar -xf CIFAR-10-C.tar

Usage:
    python eval_robustness.py --runs "runs/cifar100_*" --cifar_c_dir ./CIFAR-100-C
Writes <run>/robustness.json with clean acc/ECE, per-corruption accuracy and
mean corruption accuracy (mCA) + mean corruption ECE.
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rukd_train as R

CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
               "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform",
               "pixelate", "jpeg_compression"]


class NpyDS(torch.utils.data.Dataset):
    def __init__(self, x, y, mean, std):
        self.x, self.y = x, y
        self.mean = torch.tensor(mean).view(3, 1, 1); self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.x[i])).permute(2, 0, 1).float() / 255.0
        return (x - self.mean) / self.std, int(self.y[i])


def load_student(run_dir, device):
    a = json.load(open(os.path.join(run_dir, "args.json")))
    args = R.get_args(["--dataset", a["dataset"], "--arch", a["arch"], "--method", a["method"],
                       "--mdistiller_root", a.get("mdistiller_root", "./mdistiller")])
    C = 10 if a["dataset"] == "cifar10" else 100
    m = R.build_model(a["arch"], C, args).to(device)
    R.load_ckpt(m, os.path.join(run_dir, "final.pth"))
    return m.eval(), a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="glob of run directories")
    p.add_argument("--cifar_c_dir", required=True)
    p.add_argument("--severities", default="1,2,3,4,5")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = np.load(os.path.join(a.cifar_c_dir, "labels.npy"))
    sev = [int(s) for s in a.severities.split(",")]
    for run in sorted(glob.glob(a.runs)):
        out = os.path.join(run, "robustness.json")
        if not os.path.exists(os.path.join(run, "final.pth")) or (os.path.exists(out) and not a.overwrite):
            continue
        model, ra = load_student(run, device)
        mean, std = R.CIFAR_STATS[ra["dataset"]]
        res = {"per_corruption": {}}
        accs, eces = [], []
        for c in CORRUPTIONS:
            f = os.path.join(a.cifar_c_dir, c + ".npy")
            if not os.path.exists(f):
                print("missing", f); continue
            X = np.load(f, mmap_mode="r")
            res["per_corruption"][c] = {}
            for s in sev:
                sl = slice((s - 1) * 10000, s * 10000)
                dl = torch.utils.data.DataLoader(NpyDS(X[sl], labels[sl], mean, std), batch_size=500,
                                                 num_workers=2)
                r = R.evaluate(model, dl, device, a.amp)
                res["per_corruption"][c][s] = r
                accs.append(r["acc"]); eces.append(r["ece"])
        res["mCA"] = float(np.mean(accs)); res["mECE_corrupt"] = float(np.mean(eces))
        summ = json.load(open(os.path.join(run, "summary.json")))
        res["clean_acc"] = summ["final_test_acc"]; res["clean_ece"] = summ["final_test_ece"]
        json.dump(res, open(out, "w"), indent=1)
        print(f"{os.path.basename(run)}: clean {res['clean_acc']:.2f}  mCA {res['mCA']:.2f}  "
              f"mECE {res['mECE_corrupt']:.2f}")


if __name__ == "__main__":
    main()
