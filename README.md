# Information-Controlled Dream Expansion for Replay Coverage in Continual Learning

## Description

This repository contains the PyTorch implementation of Information-Controlled Dream Expansion (ICDE) and the experiments reported in the accompanying manuscript by Jingtao Wang, Yunhui Lv and Lei Ma.

ICDE extends rehearsal-based class-incremental learning through task-end consolidation. A class-balanced NREM phase revisits stored exemplars. A subsequent REM phase generates temporary variants of old-class exemplars and selects candidates using label consistency and class-conditional self-information. The selected images are discarded after consolidation.

The implementation supports ER, DER++, ER-ACE, BFP and SARL on CIFAR-10, CIFAR-100 and TinyImageNet-200. It includes replay-coverage diagnostics, ablation experiments and efficiency profiling.

## Dataset Information

| Dataset | Command-line identifier | RGB resolution | Training / evaluation split | Tasks × classes per task | Replay capacity (images) |
|---|---|---|---|---|---|
| CIFAR-10 | `cifar10` | 32 × 32 | Train / test | 5 × 2 | 200, 500 |
| CIFAR-100 | `cifar100` | 32 × 32 | Train / test | 10 × 10 | 500, 2000 |
| TinyImageNet-200 | `tinyimagenet` | 64 × 64 | Train / validation | 10 × 20 | 500, 4000 |

**CIFAR-10 and CIFAR-100.** On first use, torchvision downloads the [University of Toronto datasets](https://www.cs.toronto.edu/~kriz/cifar.html) to `./data`. The loaders retain the original training and test splits.

**TinyImageNet-200.** Use the [processed NumPy arrays provided by AImageLab](https://huggingface.co/datasets/aimagelab-ta/tinyimg). Each of the following four file groups contains 20 shards numbered `01` through `20`. Place all 80 files directly in `./data/TINYIMG/processed/`.

| File range | Contents |
|---|---|
| `x_train_01.npy` … `x_train_20.npy` | Training images |
| `y_train_01.npy` … `y_train_20.npy` | Training class labels |
| `x_val_01.npy` … `x_val_20.npy` | Validation images |
| `y_val_01.npy` … `y_val_20.npy` | Validation class labels |

The loader concatenates the shards within each split and partitions the images by global class label. The first task contains classes 0–19 and the last contains classes 180–199. Preserve the original labels across shards. Use `--data_root` to change the data directory and `--tiny_processed_subdir` to specify a different path relative to it.

## Code Information

| File or directory | Purpose |
|---|---|
| `main.py` | Train and evaluate one configuration across successive tasks. |
| `config.py` | Set defaults and select the training schedule by dataset, host and replay capacity. |
| `datasets/` | Load images and labels, form disjoint tasks and apply input transformations. |
| `check_tiny_processed.py` | Check TinyImageNet files, label coverage and task construction. |
| `models/` | Define ResNet-18 and the sparse ResNet-18 variant used by SARL. |
| `methods/er.py`, `methods/derpp.py`, `methods/er_ace.py`, `methods/bfp.py`, `methods/sarl.py` | Implement the five host learners. |
| `methods/replay_buffer.py`, `methods/bfp_buffer.py` | Manage the episodic memory and BFP's class-balanced buffer. |
| `methods/sleep_consolidation.py` | Perform class-balanced NREM replay. |
| `methods/rem_dream.py` | Generate, filter and score candidates, then perform REM or extra replay. |
| `utils/` | Compute metrics and diagnostics, control random seeds and write results. |
| `run_efficiency_profile.py` | Run the timing and memory benchmark and aggregate measurements across seeds. |

## Requirements

The example below uses Python 3.11. The supplied [requirements.txt](requirements.txt) specifies PyTorch 2.11.0 and torchvision 0.26.0 with CUDA 12.8, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3 and scikit-learn 1.7.2. It also installs Pillow, Matplotlib and tqdm. GPU training requires a compatible NVIDIA driver. The [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) lists alternative builds.

## Usage Instructions

### 1. Install the dependencies

Clone the repository or extract the source archive. If using the archive, open a terminal in the directory containing `main.py` and skip the first command block.

```bash
git clone https://github.com/taot523/ICDE-continual-learning.git
cd ICDE-continual-learning
```

Run the remaining commands from that directory. The following example uses Bash on Linux.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
```

### 2. Prepare the data

For CIFAR-10 and CIFAR-100, proceed directly to step 3. For TinyImageNet, download the `processed/` directory described above or use the following commands with the optional Hugging Face client.

```bash
python -m pip install huggingface_hub
hf download aimagelab-ta/tinyimg --repo-type dataset --include "processed/*.npy" --local-dir ./data/TINYIMG
```

Validate the TinyImageNet split before training.

```bash
python check_tiny_processed.py --data_root ./data --tiny_num_tasks 10
```

A successful check prints one row per task and a `PASS` message confirming 10 tasks, 20 classes per task and global labels 0–199.

### 3. Check the training pipeline

This short CIFAR-10 run trains for one epoch on each of two tasks. The second task exercises REM selection on old classes. Separate directories keep these outputs apart from the main experiments.

```bash
python main.py --dataset cifar10 --method er --buffer_size 200 --sleep_mode rem_si_high --seed 0 --max_tasks 2 --epochs_per_task 1 --output_dir ./check/results --checkpoint_dir ./check/checkpoints
```

Check that `check/results/cifar10_er_rem_si_high_m200_seed0_v811/` contains `summary.json` and `accuracy_matrix.csv`. The matrix should have two data rows. Use full runs for the reported metrics.

### 4. Run the paired experiments

The following commands compare ER with ER + ICDE on CIFAR-10 using 200 memory slots and the same seed.

```bash
python main.py --dataset cifar10 --method er --buffer_size 200 --sleep_mode none --seed 0
python main.py --dataset cifar10 --method er --buffer_size 200 --sleep_mode rem_si_high --seed 0
```

These commands run ICDE at the smaller memory capacity on each remaining dataset.

```bash
python main.py --dataset cifar100 --method er --buffer_size 500 --sleep_mode rem_si_high --seed 0
python main.py --dataset tinyimagenet --method er --buffer_size 500 --sleep_mode rem_si_high --seed 0
```

For Table 1, repeat the paired comparison for each dataset and capacity listed under Dataset Information and each `--method` value (`er`, `derpp`, `erace`, `bfp`, `sarl`). Use five distinct seeds per configuration, matching the seed and wake settings within each pair. This Bash example uses seeds 0–4 for one configuration. It writes to a separate directory so you can run it independently of the single-run examples.

```bash
for seed in 0 1 2 3 4; do
  for mode in none rem_si_high; do
    python main.py --dataset cifar10 --method er --buffer_size 200 --sleep_mode "$mode" --seed "$seed" --output_dir ./paired/results --checkpoint_dir ./paired/checkpoints
  done
done
```

### 5. Run the controls and diagnostics

Set `--sleep_mode` to select a condition. Every condition except `none` includes class-balanced NREM replay.

| Mode | Treatment |
|---|---|
| `none` | Host learner without consolidation |
| `balanced_random` | NREM only |
| `extra_replay` | Ordinary old-class replay matched in optimization steps |
| `rem_random` | Random valid candidate |
| `rem_confidence` | Highest source-class confidence |
| `rem_farthest` | Largest nearest-buffer cosine distance |
| `rem_si_low` | Low-SI selection |
| `rem_si_mid` | Mid-SI selection |
| `rem_si_high` | High-SI selection (ICDE) |

| Manuscript result | Configuration | Measurements |
|---|---|---|
| Figure 2 | CIFAR-10, ER, `none`, capacities 200, 500 and 1000 | Buffer and old-class test accuracy, feature drift, FC and NCM accuracy |
| Figure 3 and Table 2 | CIFAR-10, ER, capacity 200, modes listed above | Final accuracy, forgetting, selected self-information and nearest-buffer distance |
| Figure 4 | ER on all three datasets at both capacities, using `none`, `extra_replay` and `rem_si_high` | Final average accuracy |
| Figure A1 | Same three modes at the smaller capacity for each dataset | Average accuracy after each task |

For Table 3, run the separate CIFAR-100 benchmark with 1000 memory slots. The following example compares ER, Extra Replay and High-SI over three seeds.

```bash
python run_efficiency_profile.py --dataset cifar100 --method er --buffer_size 1000 --epochs_per_task 50 --seeds 0 1 2 --output_dir ./profile/results --checkpoint_dir ./profile/checkpoints
```

The script disables coverage diagnostics during profiling and synchronizes GPU timing when applicable. It writes `efficiency_summary.csv` and `efficiency_summary.json` to `profile/results/efficiency_benchmark_cifar100_er_m1000/`. Use `--resume` to reuse completed runs with the same settings.

### 6. Inspect and summarize the results

By default, `main.py` writes results to `results/<run_name>/` and task checkpoints to `checkpoints/<run_name>/`. The run name includes the dataset, host, consolidation mode, memory capacity and seed. Use separate output and checkpoint directories when changing the training schedule for the same run name.

| File | Contents |
|---|---|
| `accuracy_matrix.csv` | Classification accuracy after each task, with one column per evaluated task |
| `ncm_accuracy_matrix.csv` | Nearest class mean (NCM) accuracy by task |
| `diagnostics_by_task.csv` | Replay coverage and feature drift when diagnostics are enabled (default) |
| `paper_metrics.csv`, `paper_metrics.json` | Per-run metrics for the main results and ablations |
| `summary.json` | Run configuration, training metrics and consolidation logs |
| `efficiency.csv`, `efficiency.json` | Per-run measurements when profiling is enabled |

Matrix entries are fractions. Average the observed task columns in each row to obtain the task-wise accuracy curve. In `paper_metrics.csv`, fields ending in `_pct` are already expressed as percentages. Use `fc_average_accuracy_pct` for final ACC, `ncm_average_accuracy_pct` for NCM accuracy and `fc_forgetting_pct` for forgetting. The selection metrics are `rem_selected_si_mean` and `rem_selected_nn_distance_mean`.

After the five-run loop in step 4, run the following Python code from the project directory to report mean ACC and sample standard deviation for each condition.

```python
from pathlib import Path
import pandas as pd

root = Path("paired/results")
for mode in ("none", "rem_si_high"):
    files = [root / f"cifar10_er_{mode}_m200_seed{s}_v811" / "paper_metrics.csv"
             for s in range(5)]
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    acc = runs["fc_average_accuracy_pct"]
    print(f"{mode}: {acc.mean():.2f} ± {acc.std(ddof=1):.2f}%")
```

## Methodology

### Data preprocessing

The loaders assign consecutive, non-overlapping groups of labels to tasks. During wake training and standard replay, each image is padded by four pixels on each side, randomly cropped to its original size and flipped horizontally with probability 0.5. Images are represented as floating-point tensors with pixel values in [0, 1] and standardized channel by channel. Evaluation uses the same scaling and standardization without random augmentation.

| Dataset | RGB means | RGB standard deviations |
|---|---|---|
| CIFAR-10 | 0.4914, 0.4822, 0.4465 | 0.2470, 0.2435, 0.2615 |
| CIFAR-100 | 0.5071, 0.4867, 0.4408 | 0.2675, 0.2565, 0.2761 |
| TinyImageNet-200 | 0.4802, 0.4481, 0.3975 | 0.2302, 0.2265, 0.2262 |

### Learning and consolidation

1. **Wake learning.** The host learner trains on the current task and updates its replay buffer. ER, DER++, ER-ACE and BFP use ResNet-18. SARL uses a sparse ResNet-18 variant.
2. **NREM replay.** At the end of a task, ICDE samples a class uniformly from the represented classes, then samples an exemplar within that class.
3. **REM selection.** Once old classes are available, ICDE generates ten candidates per old-class source using random resized crops (scale 0.75–1.00), horizontal flips, color jitter (probability 0.80) and grayscale conversion (probability 0.05). The jitter magnitudes are 0.30 for brightness, contrast and saturation, and 0.05 for hue. It retains candidates classified as the source class. If none qualify, it keeps the candidate with the highest source-class probability.
4. **Consolidation and evaluation.** ICDE ranks eligible candidates by relative self-information under a diagonal Gaussian fitted to stored features of their class. It updates the model using selected high-information views and the original labels. The model is evaluated over all classes seen so far without task identifiers.

### Experimental protocol

`config.py` and `main.py` select the settings in Appendix A from the dataset, host and memory capacity. The default SARL schedule is `unified`. For a custom wake schedule, set `--epochs_per_task`, `--lr` and `--wake_lr_milestones`.

Each entry gives the epochs per task, initial learning rate and decay milestones, in that order. A dash denotes a constant learning rate. MultiStepLR uses a factor of 0.1 at each milestone and is reset at each task boundary.

| Host | CIFAR-10 | CIFAR-100 | TinyImageNet (500) | TinyImageNet (4000) |
|---|---|---|---|---|
| ER | 50 / 0.1 / — | 50 / 0.1 / 35,45 | 100 / 0.03 / 35,60,75 | 50 / 0.1 / 35,45 |
| DER++ | 50 / 0.03 / — | 50 / 0.03 / 35,45 | 100 / 0.03 / 35,60,75 | 50 / 0.03 / 35,45 |
| ER-ACE | 50 / 0.1 / — | 50 / 0.1 / — | 100 / 0.03 / — | 50 / 0.03 / — |
| BFP | 50 / 0.03 / — | 50 / 0.03 / — | 50 / 0.03 / — | 50 / 0.03 / — |
| SARL | 50 / 0.03 / 38 | 50 / 0.03 / 35,45 | 100 / 0.03 / 70,90 | 100 / 0.03 / 70,90 |

The training, replay and test batch sizes are 32, 32 and 256. The host optimizers use SGD with both momentum and weight decay set to zero. The BFP projection optimizer uses SGD with a learning rate of 0.1 and momentum of 0.9.

- ER uses one-pass reservoir insertion.
- DER++ uses (alpha, beta) = (0.1, 0.5), except for CIFAR-10 with M=500 and TinyImageNet with M=500, where alpha=0.2. CIFAR uses one-pass insertion. The TinyImageNet preset uses repeated insertion with trajectory logits. Stored logits remain fixed after consolidation.
- ER-ACE uses a cosine classifier with scale 10 on CIFAR and a linear classifier on TinyImageNet.
- BFP uses class-balanced reservoir sampling, gamma=1.0, and (distillation, replay CE) coefficients of (0.1, 0.5) on CIFAR and (0.3, 0.8) on TinyImageNet.
- SARL uses (alpha, beta) = (0.2, 1.0) on CIFAR and (0.5, 1.0) on TinyImageNet. The four sparse-layer activity fractions are 0.8 on CIFAR-10 and 0.9 on CIFAR-100 and TinyImageNet. The prototype weight, semantic-similarity threshold, semantic-relation weight and warm-up are 0.5, 0.8, 0.01 and 3 epochs, respectively. Memory insertion is one-pass on CIFAR and repeated on TinyImageNet.

| Consolidation parameter | CIFAR-10 / CIFAR-100 | TinyImageNet |
|---|---:|---:|
| NREM passes / batch size | 2 / 32 | 2 / 32 |
| NREM learning-rate ratio | 0.10 | 0.05 |
| REM passes / batch size | 1 / 32 | 1 / 32 |
| REM learning-rate ratio | 0.05 | 0.025 |
| Sleep gradient clipping | None | 5.0 |
| Candidates per source | 10 | 10 |
| Gaussian variance shrinkage | 0.10 | 0.10 |

Sleep learning rates are calculated relative to the initial wake learning rate. Batch-normalization running statistics are frozen during consolidation. REM targets old classes only. The High-SI band is 80–100%, with a target near the 90th percentile. The relative variance floor is 0.01.

## Citations

- Wang, J., Lv, Y. and Ma, L. *Information-Controlled Dream Expansion for Replay Coverage in Continual Learning*. Accompanying manuscript and [ICDE source code](https://github.com/taot523/ICDE-continual-learning).
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto. [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html).
- Stanford CS231n. *Tiny ImageNet-200*. The experiments use the [AImageLab processed release](https://huggingface.co/datasets/aimagelab-ta/tinyimg) documented in the [Mammoth data loader](https://aimagelab.github.io/mammoth/_modules/datasets/seq_tinyimagenet.html).

The host implementations follow Rolnick et al. (2019, ER), Buzzega et al. (2020, DER++), Caccia et al. (2022, ER-ACE), Gu et al. (2023, BFP) and Sarfraz et al. (2025, SARL). Full references appear in the manuscript.

## License and Contribution Guidelines

The ICDE source code is distributed under the [MIT License](LICENSE). CIFAR-10, CIFAR-100 and TinyImageNet-200 remain subject to the terms of their respective providers.

Please use [GitHub Issues](https://github.com/taot523/ICDE-continual-learning/issues) to report bugs or suggest improvements. For bug reports, include the command, dataset, random seed, software versions and the expected and observed behavior.
