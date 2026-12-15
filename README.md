# Information-Controlled Dream Expansion for Replay Coverage in Continual Learning

Source code accompanying the manuscript *Information-Controlled Dream Expansion for Replay Coverage in Continual Learning* (ICDE).

ICDE extends rehearsal-based class-incremental learning through task-end consolidation. A class-balanced NREM phase is followed by a REM phase that generates temporary variants of old-class exemplars and selects candidates using class-conditional relative self-information and a semantic consistency criterion. The selected variants are not added to the persistent replay buffer.

The implementation supports ER, DER++, ER-ACE, BFP and SARL on CIFAR-10, CIFAR-100 and TinyImageNet-200. It includes the consolidation controls, replay-coverage diagnostics and efficiency profiling used in the manuscript.

## Installation

Run the commands below from the repository root. Use a Python environment compatible with the PyTorch and torchvision versions in `requirements.txt`. The supplied requirements specify CUDA 12.8 builds; a compatible NVIDIA driver is required for GPU training. For CPU execution, install the corresponding CPU builds of PyTorch and torchvision instead.

```bash
pip install -r requirements.txt
python main.py --help
```

## Data

CIFAR-10 and CIFAR-100 are downloaded automatically by torchvision to `./data` when first used. The original datasets are available at [https://www.cs.toronto.edu/\~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html).

For TinyImageNet-200, the loader expects the processed arrays distributed by [AImageLab](https://huggingface.co/datasets/aimagelab-ta/tinyimg), as documented in the [Mammoth dataset implementation](https://aimagelab.github.io/mammoth/_modules/datasets/seq_tinyimagenet.html). Download the `processed/` directory and place it under `data/TINYIMG/`. The expected files are `x_train_01.npy` through `x_train_20.npy`, and the corresponding `y_train`, `x_val` and `y_val` arrays (80 files in total). Use only trusted dataset files.

```bash
python check_tiny_processed.py --data_root ./data --tiny_num_tasks 10
```

The 20 storage shards are concatenated before constructing the 10 class-incremental tasks. The original TinyImageNet archive is available at [https://cs231n.stanford.edu/tiny-imagenet-200.zip](https://cs231n.stanford.edu/tiny-imagenet-200.zip).

CIFAR-10 and CIFAR-100 use 32 × 32 images, while TinyImageNet-200 uses 64 × 64 images. The datasets are partitioned into disjoint class-incremental tasks as specified in the experimental protocol below. Dataset loading and input transformations are implemented in `datasets/`; the additional augmentation used for REM candidate generation is described in the experimental protocol.

## Experimental protocol

The default configuration follows Appendix A of the manuscript. `main.py` selects the wake and consolidation settings according to the dataset, host learner and memory capacity. Explicit command-line arguments override these settings.

|Dataset|Tasks × classes|Memory capacities|
|-|-:|-:|
|CIFAR-10|5 × 2|200, 500|
|CIFAR-100|10 × 10|500, 2000|
|TinyImageNet|10 × 20|500, 4000|

The following entries give epochs per task / initial learning rate / decay milestones. A dash denotes a constant learning rate. MultiStepLR uses a factor of 0.1 at each milestone and is reset at each task boundary.

|Host|CIFAR-10|CIFAR-100|TinyImageNet (500)|TinyImageNet (4000)|
|-|-|-|-|-|
|ER|50 / 0.1 / —|50 / 0.1 / 35,45|100 / 0.03 / 35,60,75|50 / 0.1 / 35,45|
|DER++|50 / 0.03 / —|50 / 0.03 / 35,45|100 / 0.03 / 35,60,75|50 / 0.03 / 35,45|
|ER-ACE|50 / 0.1 / —|50 / 0.1 / —|100 / 0.03 / —|50 / 0.03 / —|
|BFP|50 / 0.03 / —|50 / 0.03 / —|50 / 0.03 / —|50 / 0.03 / —|
|SARL|50 / 0.03 / 38|50 / 0.03 / 35,45|100 / 0.03 / 70,90|100 / 0.03 / 70,90|

The training, replay and test batch sizes are 32, 32 and 256. All host optimizers use SGD with zero momentum and weight decay; the BFP projection optimizer uses SGD with learning rate 0.1 and momentum 0.9.

* ER uses one-pass reservoir insertion.
* DER++ uses (alpha, beta) = (0.1, 0.5), except for CIFAR-10 with M=500 and TinyImageNet with M=500, where alpha=0.2. CIFAR uses one-pass insertion. The TinyImageNet preset uses repeated insertion with trajectory logits; stored logits are not refreshed after consolidation.
* ER-ACE uses a cosine classifier with scale 10 on CIFAR and a linear classifier on TinyImageNet.
* BFP uses class-balanced reservoir sampling, gamma=1.0, and (distillation, replay CE) coefficients of (0.1, 0.5) on CIFAR and (0.3, 0.8) on TinyImageNet.
* SARL uses (alpha, beta) = (0.2, 1.0) on CIFAR and (0.5, 1.0) on TinyImageNet. The four sparse-layer activity fractions are 0.8 on CIFAR-10 and 0.9 on CIFAR-100 and TinyImageNet. The prototype weight, semantic-similarity threshold, semantic-relation weight and warm-up are 0.5, 0.8, 0.01 and 3 epochs, respectively. Memory insertion is one-pass on CIFAR and repeated on TinyImageNet.

|Consolidation parameter|CIFAR-10 / CIFAR-100|TinyImageNet|
|-|-:|-:|
|NREM passes / batch size|2 / 32|2 / 32|
|NREM learning-rate ratio|0.10|0.05|
|REM passes / batch size|1 / 32|1 / 32|
|REM learning-rate ratio|0.05|0.025|
|Sleep gradient clipping|None|5.0|
|Candidates per source|10|10|
|Gaussian variance shrinkage|0.10|0.10|

Sleep learning rates are calculated relative to the initial wake learning rate. Batch-normalization running statistics are frozen during consolidation. REM targets old classes only. The High-SI band is 80–100%, with a target near the 90th percentile. Candidate augmentation uses crop scale (0.75, 1.0), color jitter magnitude 0.30 and grayscale probability 0.05. The implementation also uses a relative variance floor of 0.01.

### Main experiments

Example: ER on CIFAR-10 with a buffer of 200 and seed 0.

```bash
python main.py --dataset cifar10 --method er --buffer_size 200 --sleep_mode none --seed 0
python main.py --dataset cifar10 --method er --buffer_size 200 --sleep_mode rem_si_high --seed 0
```

The host identifiers are `er`, `derpp`, `erace`, `bfp` and `sarl`. Select the dataset and buffer capacity from the table above. The default SARL schedule (`unified`) implements the manuscript's epoch budgets and milestones. The `paper` option selects the original SARL schedule instead. For a custom wake schedule, use `--epochs_per_task`, `--lr` and `--wake_lr_milestones` (an empty list disables decay).

For the main experiments, perform five independent runs with matched wake settings and random seeds for each baseline–ICDE pair. Set `--seed` for each run.

### Consolidation controls

All conditions except `none` include the same class-balanced NREM phase. The following values of `--sleep_mode` select the subsequent treatment.

|Mode|Treatment|
|-|-|
|`none`|Host learner without consolidation|
|`balanced_random`|NREM only|
|`extra_replay`|Ordinary old-class replay matched in optimization steps|
|`rem_random`|Random valid candidate|
|`rem_confidence`|Highest source-class confidence|
|`rem_farthest`|Largest nearest-buffer cosine distance|
|`rem_si_low`|Low-SI selection|
|`rem_si_mid`|Mid-SI selection|
|`rem_si_high`|High-SI selection (ICDE)|

For the CIFAR-10 ablation (Figure 3 and Table 2), use ER with a buffer of 200 and select the corresponding modes above. For the memory-budget comparison (Figure 4), use `none`, `extra_replay` and `rem_si_high` at the capacities listed in the protocol table.

### Replay coverage and computational efficiency

Replay-coverage diagnostics are enabled by default. To reproduce the setup for Figure 2, run ER on CIFAR-10 in `none` mode with buffer capacities 200, 500 and 1000. The diagnostics include buffer and test accuracy, NCM accuracy and feature drift.

The efficiency benchmark (Table 3) compares ER, Extra Replay and High-SI on CIFAR-100 with a buffer of 1000 over three independent runs. Example command:

```bash
python run_efficiency_profile.py --dataset cifar100 --method er \
    --buffer_size 1000 --epochs_per_task 50 --seeds 0 1 2
```

The profiling script disables coverage diagnostics, synchronizes GPU timing when applicable and exports per-run measurements and aggregate sample standard deviations. Set `--seeds` to the desired seed values. Use a separate output directory for each experimental configuration and specify `--resume` to reuse existing results.

## Outputs and implementation

Training writes results to `results/` and task checkpoints to `checkpoints/`. Accuracy values in the matrices and unscaled metric fields are fractions (multiply by 100 for percentages); fields ending in `_pct` are already scaled. The principal outputs are:

|File|Contents|
|-|-|
|`accuracy_matrix.csv`|Task-wise classification accuracy|
|`ncm_accuracy_matrix.csv`|Task-wise NCM accuracy|
|`diagnostics_by_task.csv`|Replay coverage and feature drift|
|`paper_metrics.csv`, `paper_metrics.json`|Per-run summary metrics|
|`summary.json`|Run configuration and training/consolidation summaries|
|`efficiency.csv`, `efficiency.json`|Profiling results when enabled|

Use the per-run results to compute means and sample standard deviations across independent seeds. For the task-wise accuracy curves in Figure A1, use the accuracy matrices from ER, Extra Replay and High-SI at the smaller memory capacities in the protocol table.

`methods/rem_dream.py` contains candidate generation, semantic filtering, relative self-information estimation and REM updates. `methods/sleep_consolidation.py` implements balanced NREM replay. The remaining files in `methods/` implement the host learners and replay buffers; `datasets/` and `models/` provide the dataset protocols and network architectures. Evaluation and profiling are implemented in `utils/`.

## Citations

* Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto. [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html).
* [TinyImageNet-200](https://cs231n.stanford.edu/tiny-imagenet-200.zip). Stanford CS231n dataset archive. The processed arrays used in this implementation are available from [AImageLab](https://huggingface.co/datasets/aimagelab-ta/tinyimg), with the corresponding loader documented in [Mammoth](https://aimagelab.github.io/mammoth/_modules/datasets/seq_tinyimagenet.html).

For details of the host learning methods and the ICDE algorithm, refer to the accompanying manuscript and its references.
