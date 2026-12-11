#!/usr/bin/env python
"""
RU-KD: Reinforced Uncertainty-Aware Knowledge Distillation for Adaptive Model Compression.
One training script for CIFAR-10, CIFAR-100 and ImageNet-100 (all methods share the same protocol).

Methods (--method):
  ce        cross-entropy only (student without a teacher; also used to train teachers)
  kd        Hinton KD with fixed temperature and weights                  [baseline]
  dkd       Decoupled KD (Zhao et al., CVPR 2022)                         [baseline]
  ukd       non-RL adaptive KD: per-sample weight from a fixed rule       [simpler baselines]
            --ukd_weighting {entropy, margin, threshold, gradagree}
  rukd      RU-KD: uncertainty analyzer (state) + PPO contextual-bandit policy that outputs
            per-sample distillation actions (gate m, weight lambda; temperature tau optional)

Paper configuration of RU-KD (used for every RU-KD result in the revised manuscript):
    --method rukd --reward label_align --state_features H,M,V,S,K,E,G,P --policy_lr 1e-3 --fix_tau 4.0
  NOTE: the argparse defaults of --reward / --state_features / --policy_lr are those of earlier
  development runs and are kept unchanged so that old logs stay interpretable; always pass the flags above.

  state  H, M, V  teacher entropy, margin, variance (tau = 1)
         S        teacher-student logit cosine
         K, E     KL(p_t || p_s) / log C, student entropy / log C
         G        agreement between the KD and CE gradients
         P        training progress
  reward label_align: agreement between sample i's KD gradient and its own ground-truth CE gradient at
         the classifier layer, scaled by the chosen action, RMS-normalised and clipped to [-5, 5].
  Other options kept for the ablations / reward comparison:
         --reward {label_align, label_cos, val_align, val_progress, val_acc, train_loss}
                  (train_loss = reward of the originally submitted version)
         --policy_mode {ppo, random}   (random = untrained policy control)
         --fix_m / --fix_tau / --fix_lam   (factorial ablation)
         --state_features <subset>     (state ablation; "P" only = without the analyzer)
         --granularity {sample, batch}
         --teacher_corrupt f           (unreliable teacher: a fixed fraction f of training samples gets a
                                        confidently wrong, class-shifted teacher output)

Protocol (identical for every method within a teacher-student pair):
  * the training set minus a fixed, stratified held-out split (--val_size 5000, --split_seed 2026);
    the held-out split is used only for validation-based rewards and for reporting val accuracy;
  * the official test set is never used for training, reward or model selection;
  * primary metric = test accuracy of the LAST epoch (best-val-epoch test accuracy is also logged).

Every run writes <out_dir>/<run_name>/args.json, summary.json, history.json, the final student
checkpoint, and (rukd) per-sample policy probes (probe_epXXX.npy) for the behaviour analysis.
"""
import argparse, json, math, os, random, sys, time, glob, contextlib
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
#  Arguments
# =====================================================================
def get_args(argv=None):
    p = argparse.ArgumentParser(description="RU-KD revision experiments")
    # data
    p.add_argument("--dataset", required=True, choices=["cifar10", "cifar100", "imagenet100", "fake"])
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--val_size", type=int, default=5000, help="held-out split taken from TRAIN")
    p.add_argument("--split_seed", type=int, default=2026, help="fixed across all runs")
    p.add_argument("--train_fraction", type=float, default=1.0, help="scalability: use a fraction of train")
    p.add_argument("--label_noise", type=float, default=0.0, help="robustness: symmetric noise on train labels")
    p.add_argument("--imbalance_ratio", type=float, default=1.0, help="robustness: CIFAR-LT style, e.g. 100")
    p.add_argument("--workers", type=int, default=4)
    # models
    p.add_argument("--arch", required=True, help="student (or the model being trained when --method ce)")
    p.add_argument("--teacher_arch", default=None)
    p.add_argument("--teacher_ckpt", default=None)
    p.add_argument("--pretrained", action="store_true",
                   help="ImageNet-1k init for the trained model (use ONLY for ImageNet-100 teachers)")
    p.add_argument("--mdistiller_root", default="./mdistiller")
    # optimisation (paper protocol defaults)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--amp", action="store_true", help="bf16 autocast (A100)")
    p.add_argument("--no_amp", action="store_true", help="force fp32 (overrides --amp)")
    p.add_argument("--channels_last", action="store_true")
    # method
    p.add_argument("--method", required=True, choices=["ce", "kd", "dkd", "ukd", "rukd"])
    p.add_argument("--kd_T", type=float, default=4.0)
    p.add_argument("--kd_ce_w", type=float, default=1.0)
    p.add_argument("--kd_w", type=float, default=0.9)
    p.add_argument("--dkd_alpha", type=float, default=1.0)
    p.add_argument("--dkd_beta", type=float, default=8.0)
    p.add_argument("--dkd_warmup", type=int, default=20)
    p.add_argument("--ukd_weighting", default="entropy", choices=["entropy", "margin", "threshold", "gradagree"],
                   help="gradagree = keep KD only where its gradient agrees with the true-label gradient (no RL)")
    p.add_argument("--ukd_threshold", type=float, default=0.5)
    # RU-KD
    p.add_argument("--warmup", type=int, default=5, help="epochs of plain KD before the policy acts")
    p.add_argument("--tau_min", type=float, default=2.0)
    p.add_argument("--tau_max", type=float, default=6.0)
    p.add_argument("--init_m", type=float, default=0.9, help="policy initialised at KD-equivalent actions")
    p.add_argument("--init_tau", type=float, default=4.0)
    p.add_argument("--init_lam", type=float, default=0.9)
    p.add_argument("--fix_m", type=float, default=None)
    p.add_argument("--fix_tau", type=float, default=None)
    p.add_argument("--fix_lam", type=float, default=None)
    p.add_argument("--state_features", default="H,M,V,S,P")
    p.add_argument("--granularity", default="sample", choices=["sample", "batch"])
    p.add_argument("--policy_mode", default="ppo", choices=["ppo", "random"])
    p.add_argument("--reward", default="val_progress",
                   choices=["label_cos", "label_align", "val_align", "val_progress", "val_acc", "train_loss"],
                   help="label_align = paper setting (KD-vs-label gradient agreement); val_align = per-sample first-order "
                        "validation improvement; val_progress = batch-level validation-CE improvement; "
                        "train_loss = reward of the submitted version")
    p.add_argument("--teacher_corrupt", type=float, default=0.0,
                   help="unreliable-teacher experiment: fraction of TRAIN samples whose teacher logits are "
                        "replaced by a confidently wrong (class-shifted) prediction, fixed per sample")
    p.add_argument("--reward_scale", type=float, default=100.0)
    p.add_argument("--reward_clip", type=float, default=5.0, help="beta in the paper")
    p.add_argument("--val_batch", type=int, default=256)
    p.add_argument("--rollout", type=int, default=8, help="student steps per PPO update (sample mode)")
    p.add_argument("--policy_lr", type=float, default=3e-4)
    p.add_argument("--policy_hidden", type=int, default=64)
    p.add_argument("--ppo_clip", type=float, default=0.2)
    p.add_argument("--ppo_epochs", type=int, default=4)
    p.add_argument("--ppo_minibatch", type=int, default=1024)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=1e-3)
    p.add_argument("--init_log_std", type=float, default=-0.5)
    # logging
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="./runs")
    p.add_argument("--run_name", default=None)
    p.add_argument("--probe_epochs", default="auto", help="'auto' or comma list of epochs to dump policy probes")
    p.add_argument("--profile", action="store_true", help="per-component timing (adds cuda syncs)")
    p.add_argument("--save_ckpt", action="store_true", default=True)
    p.add_argument("--max_steps_per_epoch", type=int, default=0, help="debug only")
    p.add_argument("--resume", action="store_true",
                   help="skip if finished; continue from last.pth if a previous run was interrupted")
    a = p.parse_args(argv)
    if a.no_amp:
        a.amp = False
    return a


# =====================================================================
#  Reproducibility
# =====================================================================
def _retry(fn, what, tries=6):
    for k in range(tries):
        try:
            return fn()
        except OSError as e:
            if k == tries - 1:
                raise
            print(f"[warn] {what} failed ({e}); retrying in {5 * (k + 1)} s", flush=True)
            time.sleep(5 * (k + 1))


def save_json(obj, path, indent=None):
    def w():
        with open(path, "w") as f:
            json.dump(obj, f, indent=indent)
    _retry(w, f"write {os.path.basename(path)}")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# =====================================================================
#  Data
# =====================================================================
CIFAR_STATS = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
               "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))}
IMNET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class LabelOverride(torch.utils.data.Dataset):
    """Subset with (optionally) replaced labels; returns (x, y, index)."""
    def __init__(self, base, indices, labels=None, return_index=False):
        self.base, self.indices = base, list(indices)
        self.labels = labels  # dict idx->label or None
        self.return_index = return_index

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        x, y = self.base[j]
        if self.labels is not None:
            y = self.labels[j]
        return (x, y, j) if self.return_index else (x, y)


def stratified_split(targets, val_size, seed, num_classes):
    rng = np.random.RandomState(seed)
    targets = np.asarray(targets)
    per_class = val_size // num_classes
    val_idx, train_idx = [], []
    for c in range(num_classes):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[:per_class].tolist()); train_idx.extend(idx[per_class:].tolist())
    return sorted(train_idx), sorted(val_idx)


def subsample(train_idx, targets, args, num_classes, rng):
    targets = np.asarray(targets)
    train_idx = np.asarray(train_idx)
    if args.imbalance_ratio > 1.0:  # exponential long-tail profile (Cao et al., 2019)
        keep = []
        n_max = max(np.sum(targets[train_idx] == c) for c in range(num_classes))
        for c in range(num_classes):
            idx = train_idx[targets[train_idx] == c]
            n_c = int(n_max * (1.0 / args.imbalance_ratio) ** (c / (num_classes - 1)))
            rng.shuffle(idx); keep.extend(idx[:max(n_c, 1)].tolist())
        train_idx = np.asarray(sorted(keep))
    if args.train_fraction < 1.0:
        keep = []
        for c in range(num_classes):
            idx = train_idx[targets[train_idx] == c]
            rng.shuffle(idx); keep.extend(idx[:max(1, int(round(len(idx) * args.train_fraction)))].tolist())
        train_idx = np.asarray(sorted(keep))
    return train_idx.tolist()


def noisy_labels(train_idx, targets, rate, num_classes, rng):
    labels = {}
    n_flip = 0
    for j in train_idx:
        y = int(targets[j])
        if rng.rand() < rate:
            y_new = int(rng.randint(num_classes - 1))
            y = y_new if y_new < y else y_new + 1   # symmetric noise to a DIFFERENT class
            n_flip += 1
        labels[j] = y
    return labels, n_flip


class ImageNet100(torch.utils.data.Dataset):
    """Kaggle-style ImageNet-100: train.X1..train.X4 (25 classes each) + val.X (100 classes).
    Classes are indexed by their WordNet folder name over the UNION of all train folders,
    so the 100 classes get 100 distinct labels (the original notebook used one ImageFolder
    per train.X folder, which mapped 4 different classes onto each of 25 labels)."""
    EXTS = (".jpeg", ".jpg", ".png", ".JPEG", ".JPG", ".PNG")

    def __init__(self, root, split, transform):
        from PIL import Image  # noqa
        self.transform = transform
        if split == "train":
            dirs = sorted(glob.glob(os.path.join(root, "train*")))
            dirs = [d for d in dirs if os.path.isdir(d)]
        else:
            dirs = [d for d in sorted(glob.glob(os.path.join(root, "val*"))) if os.path.isdir(d)]
        if not dirs:
            raise FileNotFoundError(f"No {split} folders under {root}")
        all_train = [d for d in sorted(glob.glob(os.path.join(root, "train*"))) if os.path.isdir(d)]
        classes = sorted({c for d in all_train for c in os.listdir(d) if os.path.isdir(os.path.join(d, c))})
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples = []
        for d in dirs:
            for c in sorted(os.listdir(d)):
                cd = os.path.join(d, c)
                if not os.path.isdir(cd):
                    continue
                if c not in self.class_to_idx:
                    raise ValueError(f"class {c} in {d} not found in train folders")
                for fn in sorted(os.listdir(cd)):
                    if fn.endswith(self.EXTS):
                        self.samples.append((os.path.join(cd, fn), self.class_to_idx[c]))
        self.targets = [s[1] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        from PIL import Image
        path, y = self.samples[i]
        with open(path, "rb") as f:
            img = Image.open(f).convert("RGB")
        return self.transform(img), y


class FakeData(torch.utils.data.Dataset):
    """Tiny synthetic dataset for CPU smoke tests: noisy class-specific templates (learnable)."""
    def __init__(self, n, num_classes, seed, size=32):
        g = torch.Generator().manual_seed(seed)
        tmpl = torch.randn(num_classes, 3, size, size, generator=torch.Generator().manual_seed(123))
        y = torch.randint(num_classes, (n,), generator=g)
        self.x = 0.6 * tmpl[y] + torch.randn(n, 3, size, size, generator=g)
        self.targets = y.tolist()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.x[i], self.targets[i]


def build_data(args):
    import torchvision.transforms as T
    rng = np.random.RandomState(args.split_seed)
    info = {}
    if args.dataset in ("cifar10", "cifar100"):
        import torchvision.datasets as D
        mean, std = CIFAR_STATS[args.dataset]
        tr = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
        te = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        Cls = D.CIFAR10 if args.dataset == "cifar10" else D.CIFAR100
        base_tr = Cls(args.data_dir, train=True, download=True, transform=tr)
        base_va = Cls(args.data_dir, train=True, download=False, transform=te)
        test_set = Cls(args.data_dir, train=False, download=True, transform=te)
        num_classes = 10 if args.dataset == "cifar10" else 100
        targets = base_tr.targets
    elif args.dataset == "imagenet100":
        mean, std = IMNET_STATS
        tr = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
        te = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
        base_tr = ImageNet100(args.data_dir, "train", tr)
        base_va = ImageNet100(args.data_dir, "train", te)
        test_set = ImageNet100(args.data_dir, "val", te)
        num_classes = len(base_tr.class_to_idx)
        targets = base_tr.targets
        assert num_classes == 100, f"expected 100 classes, found {num_classes}"
    else:  # fake
        num_classes = 10
        base_tr = FakeData(1200, num_classes, 0); base_va = base_tr
        test_set = FakeData(400, num_classes, 1)
        targets = base_tr.targets
    train_idx, val_idx = stratified_split(targets, args.val_size, args.split_seed, num_classes)
    train_idx = subsample(train_idx, targets, args, num_classes, rng)
    labels = None
    if args.label_noise > 0:
        labels, n_flip = noisy_labels(train_idx, targets, args.label_noise, num_classes,
                                      np.random.RandomState(args.split_seed + 1))
        info["n_flipped_labels"] = n_flip
    train_set = LabelOverride(base_tr, train_idx, labels, return_index=True)
    val_set = LabelOverride(base_va, val_idx)  # held-out labels are always clean
    info.update(num_classes=num_classes, n_train=len(train_set), n_val=len(val_set), n_test=len(test_set),
                n_base=len(base_tr))
    kw = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=args.workers > 0)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                               drop_last=True, **kw)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=min(args.val_batch, len(val_set)), shuffle=True,
                                             drop_last=True, **kw)
    val_eval_loader = torch.utils.data.DataLoader(val_set, batch_size=256, shuffle=False, **kw)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False, **kw)
    return train_loader, val_loader, val_eval_loader, test_loader, info


# =====================================================================
#  Models
# =====================================================================
class LogitsOnly(nn.Module):
    """mdistiller CIFAR models return (logits, feats); keep logits."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        out = self.m(x)
        return out[0] if isinstance(out, (tuple, list)) else out


class _Basic(nn.Module):  # CIFAR ResNet-18/34 block (kuangliu-style, 3x3 stem)
    expansion = 1

    def __init__(self, i, o, s=1):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, s, 1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(o)
        self.sh = nn.Sequential()
        if s != 1 or i != o:
            self.sh = nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(out)) + self.sh(x))


class CifarResNet(nn.Module):
    def __init__(self, blocks, num_classes):
        super().__init__()
        self.inp = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make(64, blocks[0], 1); self.layer2 = self._make(128, blocks[1], 2)
        self.layer3 = self._make(256, blocks[2], 2); self.layer4 = self._make(512, blocks[3], 2)
        self.fc = nn.Linear(512, num_classes)

    def _make(self, o, n, s):
        layers = []
        for st in [s] + [1] * (n - 1):
            layers.append(_Basic(self.inp, o, st)); self.inp = o
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


class TinyNet(nn.Module):  # smoke tests only
    def __init__(self, num_classes, width=16):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1), nn.ReLU(), nn.Conv2d(width, width, 3, 2, 1),
                               nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        return self.fc(self.f(x))


def _mdistiller(args):
    root = os.path.abspath(args.mdistiller_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from mdistiller.models.cifar.resnet import resnet8x4, resnet32x4
        from mdistiller.models.cifar.wrn import wrn_16_2, wrn_40_2, wrn_40_1, wrn_16_1
        from mdistiller.models.cifar.resnetv2 import ResNet50
        from mdistiller.models.cifar.mobilenetv2 import mobile_half
    except Exception as e:
        raise ImportError(f"Could not import mdistiller models from {root}: {e}\n"
                          "Run: git clone https://github.com/megvii-research/mdistiller") from e
    return dict(resnet8x4=resnet8x4, resnet32x4=resnet32x4, wrn_16_2=wrn_16_2, wrn_40_2=wrn_40_2,
                wrn_40_1=wrn_40_1, wrn_16_1=wrn_16_1, ResNet50=ResNet50, MobileNetV2=mobile_half)


def build_model(name, num_classes, args, pretrained=False):
    if name == "tiny":
        return TinyNet(num_classes, 8)
    if name == "tiny_t":
        return TinyNet(num_classes, 64)
    if name == "tiny_s":
        return TinyNet(num_classes, 32)
    if name in ("resnet18_cifar", "resnet34_cifar"):
        return CifarResNet([2, 2, 2, 2] if name == "resnet18_cifar" else [3, 4, 6, 3], num_classes)
    if args.dataset == "imagenet100":
        import torchvision.models as tvm
        fns = {"resnet101": (tvm.resnet101, "IMAGENET1K_V1"), "resnet50": (tvm.resnet50, "IMAGENET1K_V1"),
               "resnet34": (tvm.resnet34, "IMAGENET1K_V1"), "resnet18": (tvm.resnet18, "IMAGENET1K_V1"),
               "mobilenet_v2": (tvm.mobilenet_v2, "IMAGENET1K_V1")}
        fn, w = fns[name]
        m = fn(weights=w if pretrained else None)
        if name == "mobilenet_v2":
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        else:
            m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    reg = _mdistiller(args)
    if name not in reg:
        raise ValueError(f"unknown arch {name}; options: {sorted(reg)} + resnet18_cifar, resnet34_cifar")
    return LogitsOnly(reg[name](num_classes=num_classes))


def load_ckpt(model, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("model", "state_dict", "student"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]; break
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    target = model.m if isinstance(model, LogitsOnly) else model
    missing, unexpected = target.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch for {path}: missing={missing[:5]} unexpected={unexpected[:5]}")


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def count_flops(model, shape, device):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.zeros(*shape, device=device)
        was = model.training; model.eval()
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            model(x)
        model.train(was)
        return fc.get_total_flops() / shape[0]
    except Exception:
        return None


# =====================================================================
#  Losses
# =====================================================================
def kl_per_sample(z_s, z_t, tau):
    """tau^2 * KL(p_t^tau || p_s^tau) per sample; tau: scalar or (B,)."""
    if not torch.is_tensor(tau):
        tau = torch.full((z_s.size(0),), float(tau), device=z_s.device)
    t = tau.view(-1, 1)
    log_ps = F.log_softmax(z_s / t, dim=1)
    log_pt = F.log_softmax(z_t / t, dim=1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(1)
    return kl * tau ** 2


def dkd_loss(z_s, z_t, y, alpha, beta, T):
    gt = F.one_hot(y, z_s.size(1)).float()
    other = 1.0 - gt
    ps = F.softmax(z_s / T, dim=1); pt = F.softmax(z_t / T, dim=1)
    bs = torch.stack([(ps * gt).sum(1), (ps * other).sum(1)], 1)
    bt = torch.stack([(pt * gt).sum(1), (pt * other).sum(1)], 1)
    tckd = (bt * (torch.log(bt.clamp_min(1e-12)) - torch.log(bs.clamp_min(1e-12)))).sum(1).mean() * T ** 2
    log_ps2 = F.log_softmax(z_s / T - 1000.0 * gt, dim=1)
    pt2 = F.softmax(z_t / T - 1000.0 * gt, dim=1)
    nckd = (pt2 * (torch.log(pt2.clamp_min(1e-12)) - log_ps2)).sum(1).mean() * T ** 2
    return alpha * tckd + beta * nckd


# =====================================================================
#  Uncertainty analyzer (state)
# =====================================================================
FEATURES = ["H", "M", "V", "S", "K", "E", "G", "P"]   # G = gradient agreement at tau=kd_T (needs hook)


@torch.no_grad()
def teacher_stats(z_t):
    """Teacher statistics at tau = 1. Returns normalised entropy, margin, rescaled variance."""
    C = z_t.size(1)
    p = F.softmax(z_t.float(), dim=1)
    H = -(p * torch.log(p.clamp_min(1e-12))).sum(1) / math.log(C)   # in [0, 1]
    top2 = p.topk(2, dim=1).values
    M = top2[:, 0] - top2[:, 1]
    V = p.var(dim=1, unbiased=False) * C                               # O(1) scale
    return H, M, V, p


@torch.no_grad()
def build_state(z_t, z_s, progress, feats, extra_G=None):
    """H, M, V: teacher entropy / margin / variance (tau=1).  S: teacher-student logit cosine.
    K: KL(p_t || p_s) / log C (teacher-student disagreement).  E: student entropy / log C.
    P: training progress. K and E are student-aware: on CIFAR the teacher is ~100% confident on its
    own training images, so teacher-only features are nearly constant there."""
    H, M, V, p_t = teacher_stats(z_t)
    C = z_t.size(1)
    allf = {"H": H, "M": M, "V": V}
    if "S" in feats:
        allf["S"] = F.cosine_similarity(z_t.float(), z_s.float(), dim=1)
    if "K" in feats or "E" in feats:
        log_ps = F.log_softmax(z_s.float(), dim=1)
        allf["K"] = ((p_t * (torch.log(p_t.clamp_min(1e-12)) - log_ps)).sum(1) / math.log(C)).clamp(0, 3)
        allf["E"] = -(log_ps.exp() * log_ps).sum(1) / math.log(C)
    allf["P"] = torch.full_like(H, progress)
    allf["G"] = torch.zeros_like(H) if extra_G is None else extra_G
    return torch.stack([allf[f] for f in feats], 1)


class LastLinearHook:
    """Captures the input of the student's final nn.Linear (penultimate features)."""
    def __init__(self, model):
        lin = [m for m in model.modules() if isinstance(m, nn.Linear)]
        assert lin, "student has no nn.Linear classifier"
        self.layer = lin[-1]; self.feat = None
        self.h = self.layer.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.feat = inp[0].detach().float().flatten(1)


@torch.no_grad()
def val_gradient(student, hook, xv, yv, amp, device):
    """Gradient of the mean validation CE w.r.t. the classifier weight (C x D) and bias (C)."""
    student.eval()
    with autocast(device, amp):
        z = student(xv)
    student.train()
    h = hook.feat; z = z.float()
    d = F.softmax(z, 1) - F.one_hot(yv, z.size(1)).float()
    return d.t() @ h / h.size(0), d.mean(0), F.cross_entropy(z, yv).item()


@torch.no_grad()
def kd_alignment(z_s, z_t, tau, h, Gw, gb):
    """First-order validation improvement from one SGD step on sample i's KD term, restricted to the
    classifier layer:  A_i = <dKD_i/dW, G_val> = g_i^T (G_W h_i + g_b),  g_i = tau_i (p_s^tau - p_t^tau).
    A_i > 0  => distilling sample i (at temperature tau_i) moves the student towards lower validation loss."""
    t = tau.view(-1, 1)
    g = t * (F.softmax(z_s / t, 1) - F.softmax(z_t / t, 1))
    return (g * (h @ Gw.t() + gb)).sum(1)


@torch.no_grad()
def label_cosine(z_s, z_t, y, tau):
    """Scale-free variant: cosine between the KD and CE logit-gradients. Removes the incentive of
    label_align to shrink tau (larger KD gradients / KD collapsing onto the hard label)."""
    t = tau.view(-1, 1)
    g = F.softmax(z_s / t, 1) - F.softmax(z_t / t, 1)
    d = F.softmax(z_s, 1) - F.one_hot(y, z_s.size(1)).float()
    return F.cosine_similarity(g, d, dim=1)


@torch.no_grad()
def label_alignment(z_s, z_t, y, tau, h):
    """Agreement between sample i's KD gradient and its own ground-truth CE gradient (classifier layer):
    <dKD_i/dW, dCE_i/dW> = g_i^T (p_s - y_i) (||h_i||^2 + 1).  Positive => following the teacher on this
    sample also reduces the error on its true label; negative => the teacher target conflicts with the label."""
    t = tau.view(-1, 1)
    g = t * (F.softmax(z_s / t, 1) - F.softmax(z_t / t, 1))
    d = F.softmax(z_s, 1) - F.one_hot(y, z_s.size(1)).float()
    return (g * d).sum(1) * ((h ** 2).sum(1) + 1.0)


class RunningRMS:
    def __init__(self, beta=0.99):
        self.beta, self.v = beta, None

    def __call__(self, x):
        m = float((x ** 2).mean())
        self.v = m if self.v is None else self.beta * self.v + (1 - self.beta) * m
        return x / (math.sqrt(self.v) + 1e-12)


# =====================================================================
#  Policy + PPO (contextual bandit: episode length 1)
# =====================================================================
def _logit(x):
    x = min(max(x, 1e-4), 1 - 1e-4)
    return math.log(x / (1 - x))


class Policy(nn.Module):
    """Gaussian over raw actions u in R^3; squashed by sigmoid to
         m = s(u1),  tau = tau_min + (tau_max - tau_min) s(u2),  lambda = s(u3).
       Mean head initialised so that the initial policy reproduces KD (m~1, tau~4, lambda~0.9)."""
    def __init__(self, in_dim, hidden, args):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, 3)
        self.v = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((3,), args.init_log_std))
        self.tau_min, self.tau_max = args.tau_min, args.tau_max
        nn.init.orthogonal_(self.mu.weight, gain=0.01)
        tau_frac = (args.init_tau - args.tau_min) / (args.tau_max - args.tau_min)
        with torch.no_grad():
            self.mu.bias.copy_(torch.tensor([_logit(args.init_m), _logit(tau_frac), _logit(args.init_lam)]))
        # which action dims are controlled by the policy (others fixed -> excluded from log-prob)
        self.register_buffer("active", torch.tensor([args.fix_m is None, args.fix_tau is None,
                                                     args.fix_lam is None], dtype=torch.float32))
        self.fixed = (args.fix_m, args.fix_tau, args.fix_lam)

    def dist(self, s):
        h = self.body(s)
        mu = self.mu(h)
        std = self.log_std.clamp(-5, 1).exp().expand_as(mu)
        return torch.distributions.Normal(mu, std), self.v(h).squeeze(-1)

    def logp(self, d, u):
        y = torch.sigmoid(u)
        jac = torch.log(y.clamp_min(1e-6)) + torch.log((1 - y).clamp_min(1e-6))  # log|dy/du|
        return ((d.log_prob(u) - jac) * self.active).sum(-1)

    def entropy(self, d):
        return (d.entropy() * self.active).sum(-1)

    def params(self, u):
        y = torch.sigmoid(u)
        m = y[:, 0]; tau = self.tau_min + (self.tau_max - self.tau_min) * y[:, 1]; lam = y[:, 2]
        fm, ft, fl = self.fixed
        if fm is not None: m = torch.full_like(m, fm)
        if ft is not None: tau = torch.full_like(tau, ft)
        if fl is not None: lam = torch.full_like(lam, fl)
        return m, tau, lam

    @torch.no_grad()
    def act(self, s):
        d, v = self.dist(s)
        u = d.sample()
        return u, self.logp(d, u), v


class PPO:
    def __init__(self, policy, args):
        self.pi, self.a = policy, args
        self.opt = torch.optim.Adam(policy.parameters(), lr=args.policy_lr)
        self.buf = []

    def store(self, s, u, logp, v, r):
        if not torch.is_tensor(r):
            r = torch.full((s.size(0),), float(r), device=s.device)
        self.buf.append((s, u, logp, v, r.float()))

    def update(self):
        s, u, lp_old, v_old, r = [torch.cat(x) for x in zip(*self.buf)]
        self.buf = []
        adv = r - v_old
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)       # normalised over the whole buffer
        out = defaultdict(list)
        n = s.size(0)
        mb = min(self.a.ppo_minibatch, n)
        for _ in range(self.a.ppo_epochs):
            perm = torch.randperm(n, device=s.device)
            for idx in perm.split(mb):
                d, v = self.pi.dist(s[idx])
                lp = self.pi.logp(d, u[idx])
                ratio = torch.exp(lp - lp_old[idx])
                a = adv[idx]
                l_pi = -torch.min(ratio * a, ratio.clamp(1 - self.a.ppo_clip, 1 + self.a.ppo_clip) * a).mean()
                l_v = F.mse_loss(v, r[idx])
                l_ent = -self.pi.entropy(d).mean()
                loss = l_pi + self.a.vf_coef * l_v + self.a.ent_coef * l_ent
                self.opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(self.pi.parameters(), 0.5)
                self.opt.step()
                out["pi_loss"].append(l_pi.item()); out["v_loss"].append(l_v.item())
                out["clip_frac"].append(((ratio - 1).abs() > self.a.ppo_clip).float().mean().item())
                out["approx_kl"].append((lp_old[idx] - lp).mean().item())
        return {k: float(np.mean(v)) for k, v in out.items()}


# =====================================================================
#  Evaluation
# =====================================================================
@torch.no_grad()
def evaluate(model, loader, device, amp, n_bins=15, return_stats=False):
    model.eval()
    correct, n, nll = 0, 0, 0.0
    confs, accs, ents = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device, amp):
            z = model(x)
        z = z.float()
        p = F.softmax(z, 1)
        conf, pred = p.max(1)
        correct += (pred == y).sum().item(); n += y.numel()
        nll += F.cross_entropy(z, y, reduction="sum").item()
        confs.append(conf.cpu()); accs.append((pred == y).float().cpu())
        if return_stats:
            ents.append((-(p * torch.log(p.clamp_min(1e-12))).sum(1) / math.log(z.size(1))).cpu())
    model.train()
    conf = torch.cat(confs); acc = torch.cat(accs)
    ece = 0.0
    edges = torch.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        msk = (conf > lo) & (conf <= hi)
        if msk.any():
            ece += msk.float().mean().item() * abs(acc[msk].mean().item() - conf[msk].mean().item())
    res = {"acc": 100.0 * correct / n, "nll": nll / n, "ece": 100.0 * ece}
    if return_stats:
        e = torch.cat(ents)
        res.update(mean_norm_entropy=e.mean().item(), median_norm_entropy=e.median().item())
    return res


def autocast(device, amp):
    if amp and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class Timer:
    def __init__(self, on, device):
        self.on, self.device, self.t = on, device, defaultdict(float)

    @contextlib.contextmanager
    def __call__(self, key):
        if not self.on:
            yield; return
        if self.device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); yield
        if self.device.type == "cuda": torch.cuda.synchronize()
        self.t[key] += time.perf_counter() - t0


# =====================================================================
#  Main training
# =====================================================================
def default_run_name(a):
    parts = [a.dataset, f"{a.teacher_arch}-{a.arch}" if a.teacher_arch else a.arch, a.method]
    if a.method == "rukd":
        parts += [a.reward, a.policy_mode, a.granularity, f"w{a.warmup}", f"t{a.tau_min:g}-{a.tau_max:g}"]
        fx = "".join(n for n, v in zip("mtl", (a.fix_m, a.fix_tau, a.fix_lam)) if v is not None)
        if fx: parts.append("fix" + fx)
        if a.state_features != "H,M,V,S,P": parts.append("s" + a.state_features.replace(",", ""))
    if a.method == "ukd": parts.append(a.ukd_weighting)
    if a.teacher_corrupt: parts.append(f"tc{a.teacher_corrupt:g}")
    if a.epochs != 100: parts.append(f"e{a.epochs}")
    if a.lr != 0.05: parts.append(f"lr{a.lr:g}")
    if a.no_amp: parts.append("fp32")
    if a.label_noise: parts.append(f"noise{a.label_noise:g}")
    if a.imbalance_ratio > 1: parts.append(f"lt{a.imbalance_ratio:g}")
    if a.train_fraction < 1: parts.append(f"frac{a.train_fraction:g}")
    parts.append(f"s{a.seed}")
    return "_".join(parts)


def main(argv=None):
    args = get_args(argv)
    run = args.run_name or default_run_name(args)
    out = os.path.join(args.out_dir, run)
    if args.resume and os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] {run} already finished"); return
    os.makedirs(out, exist_ok=True)
    lock = os.path.join(out, "RUNNING.lock")
    import socket
    host = socket.gethostname()
    if os.path.exists(lock):
        # a lock written on THIS machine by a live rukd_train process = a duplicate of this exact run
        try:
            L = json.load(open(lock))
            alive = (L.get("host") == host and L.get("pid") != os.getpid()
                     and "rukd_train" in open(f"/proc/{L['pid']}/cmdline").read())
        except Exception:
            alive = False
        if alive:
            raise SystemExit(f"[{run}] already running in process {L['pid']}; refusing to start a duplicate")
    save_json({"pid": os.getpid(), "host": host, "t": time.time()}, lock)
    save_json(vars(args), os.path.join(out, "args.json"), indent=1)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, val_eval_loader, test_loader, info = build_data(args)
    C = info["num_classes"]
    print(f"[{run}] data: {info}")

    student = build_model(args.arch, C, args, pretrained=args.pretrained).to(device)
    teacher = None
    if args.method != "ce":
        assert args.teacher_arch and args.teacher_ckpt, "KD methods need --teacher_arch and --teacher_ckpt"
        teacher = build_model(args.teacher_arch, C, args).to(device)
        load_ckpt(teacher, args.teacher_ckpt)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    if args.channels_last:
        student = student.to(memory_format=torch.channels_last)
        if teacher is not None: teacher = teacher.to(memory_format=torch.channels_last)

    img = 224 if args.dataset == "imagenet100" else 32
    summary = {"run": run, "data": info, "student_params": count_params(student),
               "student_flops": count_flops(student, (1, 3, img, img), device)}

    # ---------- teacher sanity check (answers the Fig. 5 entropy question) ----------
    if teacher is not None:
        tv = evaluate(teacher, test_loader, device, args.amp, return_stats=True)
        summary["teacher_test"] = tv
        summary["teacher_params"] = count_params(teacher)
        print(f"[{run}] teacher test acc {tv['acc']:.2f}  ECE {tv['ece']:.2f}  "
              f"mean H/logC {tv['mean_norm_entropy']:.3f}")
        if tv["mean_norm_entropy"] > 0.9 and args.dataset != "fake":
            print("WARNING: teacher predictions are near-uniform -> wrong checkpoint/preprocessing?")

    opt = torch.optim.SGD(student.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.wd,
                          nesterov=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    policy = ppo = None
    feats = [f for f in args.state_features.split(",") if f]
    if args.method == "rukd":
        assert all(f in FEATURES for f in feats), f"state features must be in {FEATURES}"
        policy = Policy(len(feats), args.policy_hidden, args).to(device)
        ppo = PPO(policy, args)
        summary["policy_params"] = count_params(policy)
        summary["policy_flops_per_sample"] = count_flops(policy.body, (1, len(feats)), device)
    hook = LastLinearHook(student) if ((args.method == "rukd" and (args.reward in ("val_align", "label_align", "label_cos")
                                                                    or "G" in feats))
                                       or (args.method == "ukd" and args.ukd_weighting == "gradagree")) else None
    g_scale = RunningRMS()
    rms = RunningRMS()
    # unreliable-teacher experiment: fixed per-sample class shift of the teacher logits
    corrupt_shift = None
    if args.teacher_corrupt > 0 and teacher is not None:
        crng = np.random.RandomState(args.split_seed + 7)
        tr_idx = np.asarray(train_loader.dataset.indices)
        chosen = crng.choice(tr_idx, int(round(args.teacher_corrupt * len(tr_idx))), replace=False)
        corrupt_shift = torch.zeros(info["n_base"], dtype=torch.long)
        corrupt_shift[torch.as_tensor(chosen)] = torch.as_tensor(crng.randint(1, C, size=len(chosen)))
        corrupt_shift = corrupt_shift.to(device)
        summary["n_teacher_corrupted"] = int(len(chosen))
    if args.probe_epochs == "auto":
        probe_epochs = sorted({args.warmup, args.epochs // 4, args.epochs // 2, (3 * args.epochs) // 4,
                               args.epochs - 1})
    else:
        probe_epochs = [int(e) for e in args.probe_epochs.split(",") if e != ""]

    hist = []
    val_iter = iter(val_loader)

    def next_val():
        nonlocal val_iter
        try:
            return next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader); return next(val_iter)

    @torch.no_grad()
    def val_metrics(xv, yv):
        student.eval()
        with autocast(device, args.amp):
            z = student(xv)
        student.train()
        z = z.float()
        return F.cross_entropy(z, yv).item(), (z.argmax(1) == yv).float().mean().item()

    best_val, best_val_test, best_val_epoch = -1, None, -1
    start_ep, prev_elapsed = 0, 0.0
    last_path = os.path.join(out, "last.pth")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        (student.m if isinstance(student, LogitsOnly) else student).load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if policy is not None and ck.get("policy") is not None:
            policy.load_state_dict(ck["policy"]); ppo.opt.load_state_dict(ck["ppo_opt"])
        hist = ck["hist"]; start_ep = ck["epoch"] + 1; prev_elapsed = ck["elapsed"]
        best_val, best_val_test, best_val_epoch = ck["best"]
        print(f"[{run}] resumed from epoch {start_ep}")
    total_t0 = time.time() - prev_elapsed
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(start_ep, args.epochs):
        student.train()
        timer = Timer(args.profile, device)
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        agg = defaultdict(list); probes = []
        win_val, prev_val_loss, val_grad = None, None, None
        for step, batch in enumerate(train_loader):
            x, y = batch[0], batch[1]
            bidx = batch[2] if len(batch) > 2 else None
            if args.max_steps_per_epoch and step >= args.max_steps_per_epoch:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if args.channels_last: x = x.to(memory_format=torch.channels_last)
            with timer("teacher_fwd"):
                if teacher is not None:
                    with torch.no_grad(), autocast(device, args.amp):
                        z_t = teacher(x)
                    z_t = z_t.float()
                    shift = None
                    if corrupt_shift is not None:
                        shift = corrupt_shift[bidx.to(device)]
                        ar = torch.arange(C, device=device)
                        z_t = z_t.gather(1, (ar[None, :] - shift[:, None]) % C)
            with timer("student_fwd_bwd"):
                with autocast(device, args.amp):
                    z_s = student(x)
                z_s = z_s.float()
            h_tr = hook.feat if hook is not None else None
            ce = F.cross_entropy(z_s, y)
            store = None
            # ------------------------------------------------ losses
            if args.method == "ce":
                loss = ce
            elif args.method == "kd":
                kd = kl_per_sample(z_s, z_t, args.kd_T).mean()
                loss = args.kd_ce_w * ce + args.kd_w * kd
                agg["kd"].append(kd.item())
            elif args.method == "dkd":
                ramp = min((ep + 1) / max(args.dkd_warmup, 1), 1.0)
                kd = dkd_loss(z_s, z_t, y, args.dkd_alpha, args.dkd_beta, args.kd_T)
                loss = ce + ramp * kd
                agg["kd"].append(kd.item())
            elif args.method == "ukd":
                H, M, V, p = teacher_stats(z_t)
                if args.ukd_weighting == "entropy":
                    w = 1.0 - H
                elif args.ukd_weighting == "margin":
                    w = M
                elif args.ukd_weighting == "gradagree":
                    tt = torch.full((x.size(0),), args.kd_T, device=device)
                    w = (label_alignment(z_s.detach(), z_t, y, tt, h_tr) > 0).float()
                else:
                    w = (p.max(1).values >= args.ukd_threshold).float()
                w = w / w.mean().clamp_min(1e-6)        # redistribute, keep the mean KD weight = kd_w
                kd = (w * kl_per_sample(z_s, z_t, args.kd_T)).mean()
                loss = args.kd_ce_w * ce + args.kd_w * kd
                agg["kd"].append(kd.item()); agg["w_std"].append(w.std().item())
            else:  # rukd
                warm = ep < args.warmup
                with timer("analyzer_policy"):
                    G = None
                    if "G" in feats:
                        tt = torch.full((x.size(0),), args.kd_T, device=device)
                        G = torch.tanh(g_scale(label_alignment(z_s.detach(), z_t, y, tt, h_tr)))
                    s = build_state(z_t, z_s.detach(), ep / args.epochs, feats, G)
                    if warm:
                        B = x.size(0)
                        m = torch.full((B,), args.fix_m if args.fix_m is not None else 1.0, device=device)
                        tau = torch.full((B,), args.fix_tau if args.fix_tau is not None else args.init_tau,
                                         device=device)
                        lam = torch.full((B,), args.fix_lam if args.fix_lam is not None else args.init_lam,
                                         device=device)
                    else:
                        s_in = s.mean(0, keepdim=True) if args.granularity == "batch" else s
                        u, lp, v = policy.act(s_in)
                        m, tau, lam = policy.params(u)
                        if args.granularity == "batch":
                            B = x.size(0)
                            m, tau, lam = m.expand(B), tau.expand(B), lam.expand(B)
                        store = (s_in, u, lp, v)
                kd_ps = kl_per_sample(z_s, z_t, tau)
                kd = (lam * m * kd_ps).mean()
                loss = ce + kd
                agg["kd"].append(kd.item()); agg["m"].append(m.mean().item())
                agg["tau"].append(tau.mean().item()); agg["lam"].append(lam.mean().item())
                agg["lam_m"].append((lam * m).mean().item())
                need_reward = store is not None and args.policy_mode == "ppo"
                if need_reward and args.reward in ("val_progress", "val_acc", "val_align") and win_val is None:
                    with timer("reward_eval"):
                        win_val = next_val()
                        win_val = (win_val[0].to(device, non_blocking=True), win_val[1].to(device, non_blocking=True))
                        if args.reward == "val_align":
                            val_grad = val_gradient(student, hook, *win_val, args.amp, device)
                        else:
                            prev_val_loss = val_metrics(*win_val)[0]
                r_align = None
                if need_reward and args.reward in ("val_align", "label_align", "label_cos"):
                    with timer("reward_eval"):
                        if args.reward == "val_align":   # first-order validation gain of this sample's KD term
                            A = kd_alignment(z_s.detach(), z_t, tau, h_tr, val_grad[0], val_grad[1])
                        elif args.reward == "label_align":  # agreement of KD and true-label gradients
                            A = label_alignment(z_s.detach(), z_t, y, tau, h_tr)
                        else:                               # scale-free agreement (cosine)
                            A = label_cosine(z_s.detach(), z_t, y, tau)
                        r_align = lam * m * A
                        if shift is not None:
                            cm = shift > 0
                            if cm.any() and (~cm).any():
                                agg["A_clean"].append(A[~cm].mean().item()); agg["A_corrupt"].append(A[cm].mean().item())
                                agg["Apos_clean"].append((A[~cm] > 0).float().mean().item())
                                agg["Apos_corrupt"].append((A[cm] > 0).float().mean().item())
                if ep in probe_epochs and step % 10 == 0:
                    H, M, V, p = teacher_stats(z_t)
                    cor = (shift > 0).float() if shift is not None else torch.zeros_like(H)
                    probes.append(torch.stack([H, M, (p.argmax(1) == y).float(), m, tau, lam, cor], 1).cpu())
            # ------------------------------------------------ student step
            with timer("student_fwd_bwd"):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 5.0)
                opt.step()
            agg["loss"].append(loss.item()); agg["ce"].append(ce.item())
            agg["train_acc"].append((z_s.argmax(1) == y).float().mean().item())
            # ------------------------------------------------ reward + PPO
            if args.method == "rukd" and store is not None and args.policy_mode == "ppo":
                with timer("reward_eval"):
                    if args.reward in ("val_align", "label_align", "label_cos"):
                        r = r_align if args.granularity == "sample" else r_align.mean().view(1)
                    elif args.reward == "val_progress":
                        new_loss = val_metrics(*win_val)[0]
                        r = prev_val_loss - new_loss       # independent of lambda, m, tau by construction
                        prev_val_loss = new_loss
                    elif args.reward == "val_acc":
                        r = val_metrics(*win_val)[1]
                    else:                                  # original reward of the submitted paper
                        r = -loss.item()
                if args.reward == "label_cos":
                    r = r.clamp(-1, 1)
                    agg["reward"].append(r.mean().item()); agg["reward_pos_frac"].append((r > 0).float().mean().item())
                elif args.reward in ("val_align", "label_align"):
                    r = rms(r).clamp(-args.reward_clip, args.reward_clip)
                    agg["reward"].append(r.mean().item()); agg["reward_pos_frac"].append((r > 0).float().mean().item())
                else:
                    r = float(np.clip(r * (args.reward_scale if args.reward == "val_progress" else 1.0),
                                      -args.reward_clip, args.reward_clip))
                    agg["reward"].append(r)
                ppo.store(*store, r)
                n_needed = args.rollout if args.granularity == "sample" else max(args.rollout, 32)
                if len(ppo.buf) >= n_needed:
                    with timer("ppo_update"):
                        st = ppo.update()
                    for k, v_ in st.items(): agg["ppo_" + k].append(v_)
                    win_val = None                          # new validation batch for next window
        sched.step()
        if device.type == "cuda": torch.cuda.synchronize()
        sec = time.time() - t0
        te = evaluate(student, test_loader, device, args.amp)
        va = evaluate(student, val_eval_loader, device, args.amp)
        row = {"epoch": ep, "sec": sec, "test_acc": te["acc"], "test_ece": te["ece"], "test_nll": te["nll"],
               "val_acc": va["acc"], "val_nll": va["nll"], "lr": opt.param_groups[0]["lr"]}
        row.update({k: float(np.mean(v)) for k, v in agg.items()})
        if args.profile: row.update({"t_" + k: v for k, v in timer.t.items()})
        if policy is not None:
            row["policy_std"] = policy.log_std.clamp(-5, 1).exp().tolist()
        hist.append(row)
        if probes:
            arr = torch.cat(probes).numpy()
            _retry(lambda: np.save(os.path.join(out, f"probe_ep{ep:03d}.npy"), arr), "probe save")
        if va["acc"] > best_val:
            best_val, best_val_test, best_val_epoch = va["acc"], te["acc"], ep
        msg = (f"[{run}] ep {ep+1:3d}/{args.epochs} loss {row['loss']:.3f} test {te['acc']:.2f} "
               f"val {va['acc']:.2f} {sec:.0f}s")
        if "lam_m" in row: msg += f" lam*m {row['lam_m']:.3f} tau {row['tau']:.2f}"
        if "reward" in row: msg += f" R {row['reward']:+.3f}"
        print(msg, flush=True)
        save_json(hist, os.path.join(out, "history.json"))
        ck_state = {"model": (student.m if isinstance(student, LogitsOnly) else student).state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "policy": policy.state_dict() if policy is not None else None,
                    "ppo_opt": ppo.opt.state_dict() if ppo is not None else None,
                    "hist": hist, "epoch": ep, "elapsed": time.time() - total_t0,
                    "best": (best_val, best_val_test, best_val_epoch)}
        tmp = last_path + f".tmp{os.getpid()}"
        def _ck():
            torch.save(ck_state, tmp); os.replace(tmp, last_path)
        _retry(_ck, "checkpoint save")

    final = evaluate(student, test_loader, device, args.amp)
    summary.update({
        "final_test_acc": final["acc"], "final_test_ece": final["ece"], "final_test_nll": final["nll"],
        "best_val_acc": best_val, "test_acc_at_best_val": best_val_test, "best_val_epoch": best_val_epoch,
        "max_test_acc_over_epochs_DO_NOT_REPORT": max(h["test_acc"] for h in hist),
        "total_train_hours": (time.time() - total_t0) / 3600,
        "mean_epoch_sec": float(np.mean([h["sec"] for h in hist])),
        "peak_gpu_mem_MB": torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "args": vars(args)})
    if args.profile:
        keys = sorted({k for h in hist for k in h if k.startswith("t_")})
        summary["profile_sec_per_epoch"] = {k: float(np.mean([h.get(k, 0) for h in hist])) for k in keys}
    if args.save_ckpt:
        _retry(lambda: torch.save({"model": (student.m if isinstance(student, LogitsOnly) else student).state_dict(),
                    "policy": policy.state_dict() if policy is not None else None, "args": vars(args)},
                   os.path.join(out, "final.pth")), "final checkpoint save")
    save_json(summary, os.path.join(out, "summary.json"), indent=1)
    for f_ in (last_path, lock):
        if os.path.exists(f_):
            os.remove(f_)
    print(f"[{run}] DONE final test acc {final['acc']:.2f}  ECE {final['ece']:.2f}  "
          f"({summary['total_train_hours']:.2f} h)")
    return summary


if __name__ == "__main__":
    main()
