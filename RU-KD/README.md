# RU-KD: Reinforced Uncertainty-Aware Knowledge Distillation

Code for the manuscript

> **Reinforced Uncertainty-Aware Knowledge Distillation for Adaptive Model Compression**
> Bharat Choudhary, Deepak Singh, Dilip Singh Sisodia
> Department of Computer Science and Engineering, National Institute of Technology Raipur, India
> *Manuscript under review at Pattern Recognition (PR-D-26-10824).*

RU-KD learns, for every training sample, how much the student should follow the teacher.
An uncertainty analyzer describes each sample with an 8-feature state. A small PPO policy (4,999 parameters)
used as a contextual bandit maps this state to a per-sample distillation gate *m* and weight *λ*.
The reward measures whether the teacher's gradient on that sample agrees with the gradient of the
ground-truth label. The policy therefore learns to turn distillation down on samples where the teacher is wrong.
At test time the student is an ordinary network: RU-KD adds no inference cost.

This repository contains the training code for all methods (CE, KD, DKD, rule-based adaptive KD baselines and RU-KD)
and the scripts that generate, run and summarise every experiment of the paper.

---

## 1. Repository layout

```
RU-KD/
├── src/
│   ├── rukd_train.py               # one training script: --method {ce, kd, dkd, ukd, rukd}
│   ├── make_queues.py              # writes every experiment of the paper as queue files
│   ├── run_queue.py                # runs a queue with N parallel jobs (resumable)
│   ├── queue_progress.py           # progress of the queues
│   ├── eval_robustness.py          # CIFAR-10-C / CIFAR-100-C evaluation of finished runs
│   ├── make_paper_artifacts.py     # builds all tables (LaTeX + Markdown) and figures from finished runs
│   ├── make_reward_table_matched.py# reward comparison with everything else fixed (paper Table 6)
│   ├── aggregate_results.py        # alternative summary: CSV tables + paired t-test / Wilcoxon
│   ├── pilot3_decision.py          # pilot study used to fix the final RU-KD configuration
│   ├── prep_imagenet100.py         # resizes ImageNet-100 to 256 px (faster data loading)
│   └── runlib.py                   # helpers to load and classify runs
├── scripts/
│   ├── smoke_test.sh               # 1-minute CPU check of the whole pipeline (synthetic data)
│   ├── run_paper_experiments.sh    # all paper experiments, in the order we ran them
│   └── reproduce_tables.sh         # build all tables/figures from finished runs
├── notebooks/
│   └── colab_runner.ipynb          # the same workflow on Google Colab
├── requirements.txt
└── LICENSE
```

## 2. Installation

```bash
git clone https://github.com/<your-username>/RU-KD.git
cd RU-KD
pip install -r requirements.txt

# model definitions and released CIFAR teacher checkpoints come from mdistiller (Zhao et al., CVPR 2022)
git clone https://github.com/megvii-research/mdistiller.git
mkdir -p mdistiller/download_ckpts && cd mdistiller/download_ckpts
wget https://github.com/megvii-research/mdistiller/releases/download/checkpoints/cifar_teachers.tar
tar -xf cifar_teachers.tar && cd ../..
```

CIFAR-10/100 are downloaded automatically by torchvision into `./data`.
We used PyTorch 2.x with bf16 autocast (`--amp`), and one NVIDIA A100 per job.

Quick check that everything runs (CPU, synthetic data, about a minute):

```bash
bash scripts/smoke_test.sh
```

### Where is the method implemented?

The whole method is in `src/rukd_train.py` (kept as one file: it is exactly the code used for the paper).

| Component | Location in `src/rukd_train.py` |
|---|---|
| Uncertainty analyzer: 8-feature state (H, M, V, S, K, E, G, P) | `teacher_stats`, `build_state` (section "Uncertainty analyzer") |
| Label-alignment reward (and the alternative rewards) | `label_alignment`, `kd_alignment`, `label_cosine`, `RunningRMS` |
| Policy network (MLP 2×64, Gaussian head, value head, sigmoid squashing) | class `Policy` |
| PPO update (contextual bandit) | class `PPO` |
| KD and DKD losses | `kl_per_sample`, `dkd_loss` |
| Training loop: warm-up, per-sample actions (m, λ), student update, reward, PPO update every 8 steps | `main()` |
| Unreliable-teacher corruption (`--teacher_corrupt`) | `main()` |
| Evaluation (accuracy, ECE, NLL) | `evaluate` |

Network architectures are standard. The CIFAR models come from mdistiller, ResNet-18/34 for CIFAR are defined in the file (`CifarResNet`), and the ImageNet-100 models come from torchvision (`build_model`).

## 3. Training a single model

The RU-KD configuration used for **every** RU-KD result in the paper:

```bash
python src/rukd_train.py --dataset cifar100 --data_dir ./data --amp --mdistiller_root ./mdistiller \
    --arch resnet8x4 --teacher_arch resnet32x4 \
    --teacher_ckpt ./mdistiller/download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth \
    --lr 0.05 --wd 5e-4 --seed 0 --out_dir ./work/runs \
    --method rukd --reward label_align --state_features H,M,V,S,K,E,G,P --policy_lr 1e-3 --fix_tau 4.0
```

> **Note.** The argparse defaults of `--reward`, `--state_features` and `--policy_lr` belong to earlier development
> runs. We kept them unchanged so that the logged `args.json` files stay consistent with the code. Always pass the four RU-KD flags above
> (the queue generator does this for you).

Baselines with the same protocol:

```bash
... --method ce                                   # student without teacher
... --method kd  --kd_ce_w 1.0 --kd_w 0.9         # KD, tau = 4
... --method dkd --dkd_beta 8.0                   # DKD (beta = 6 for WRN-40-2 -> WRN-16-2)
... --method ukd --ukd_weighting gradagree        # gradient-agreement rule (no RL)
... --method ukd --ukd_weighting threshold        # confidence-threshold KD
... --method rukd ... --teacher_corrupt 0.3       # unreliable teacher: 30% of samples get a wrong teacher output
```

Each run writes `args.json`, `history.json`, `summary.json` and `final.pth` to `<out_dir>/<run_name>/`.
RU-KD runs also write `probe_epXXX.npy` (per-sample state features and actions at selected epochs).

**Protocol.** 45,000/5,000 stratified train/validation split (seed 2026), the test set is never used for
training or selection, final-epoch test accuracy, 3 seeds (0, 1, 2), SGD (momentum 0.9), learning rate 0.05 with a cosine schedule,
batch 128. CIFAR runs use 100 epochs and weight decay 5e-4. ImageNet-100 runs use 40 epochs and weight decay 1e-4 (4e-5 for MobileNetV2).

## 4. Reproducing all experiments

```bash
bash scripts/run_paper_experiments.sh ./work     # trains teachers, baselines, RU-KD, ablations, ...
bash scripts/reproduce_tables.sh ./work          # builds tables/figures in ./work/paper_artifacts
```

`make_queues.py` writes one queue file per experiment group. Its defaults are the settings used in the paper.
`run_queue.py` skips finished runs and resumes interrupted ones, so both scripts can be re-run safely.

| Queue | Content |
|---|---|
| `tier0_teachers_cifar`, `tier0_teachers_imagenet100`, `tier0_weak_teacher` | teachers we trained (ImageNet-100 teachers start from ImageNet-1k weights) |
| `safe_baselines`, `mbv2_baselines` | CE / KD / DKD / rule-based adaptive KD on all pairs and teacher conditions |
| `final_cifar` | RU-KD main results, unreliable teachers, reward comparison, ablations, sensitivity, robustness, scalability, cost profile |
| `final_imagenet100` | ImageNet-100 baselines, RU-KD and cost profile |
| `tier10_corrupt_extra` | random policy and reduced-state RU-KD with 30% wrong teacher outputs |
| `pilot3` | pilot study used to choose the final configuration (`pilot3_decision.py`) |

ImageNet-100: place the raw data (`train.X1` … `train.X4`, `val.X`) in a folder and run
`python src/prep_imagenet100.py --src <raw folder> --dst ./data/imagenet100_256` first.
Corruption robustness needs CIFAR-100-C / CIFAR-10-C from Zenodo (see the header of `src/eval_robustness.py`).

## 5. Tables and figures

`bash scripts/reproduce_tables.sh ./work` builds every table and figure of the paper from the finished runs in `./work/runs`:
main results, reward comparison (`T2b_reward_matched`), unreliable teachers, ablations, policy behaviour,
sensitivity, robustness, scalability and training cost. Model checkpoints and our run logs are available from the authors on request.

## 6. Summary of the findings

* With a **reliable teacher**, RU-KD matches KD (differences within about ±0.6 points, mostly not significant)
  and stays below DKD on most pairs.
* With **unreliable teachers**, RU-KD degrades much less than KD and DKD
  (ResNet32×4 → ResNet8×4, 30% wrong teacher outputs: 71.24% vs 69.07% for KD and 65.70% for DKD).
  It is on par with a hand-designed gradient-agreement rule, which uses the same signal without RL.
* A random (untrained) policy and the reward of the originally submitted version (training loss) both perform worse.
  The training-loss reward drives λ·m to zero, which switches distillation off.

See the paper for the full tables.

## 7. Citation

The paper is under review. Until it is published, please cite this repository:

```bibtex
@misc{choudhary2026rukd,
  author = {Choudhary, Bharat and Singh, Deepak and Sisodia, Dilip Singh},
  title  = {{RU-KD}: Reinforced Uncertainty-Aware Knowledge Distillation for Adaptive Model Compression},
  year   = {2026},
  howpublished = {\url{https://github.com/<your-username>/RU-KD}},
  note   = {Code for the manuscript under review at Pattern Recognition}
}
```

## 8. Acknowledgements

Model definitions and CIFAR teacher checkpoints are from
[mdistiller](https://github.com/megvii-research/mdistiller) (MIT license).
CIFAR-C data are from Hendrycks and Dietterich (ICLR 2019).

## License

MIT (see `LICENSE`).
