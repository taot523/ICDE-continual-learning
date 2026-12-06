import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import DEFAULTS, paper_protocol
from datasets.split_cifar10 import get_split_cifar10_tasks
from datasets.split_cifar100 import get_split_cifar100_tasks
from datasets.split_tinyimagenet import get_split_tinyimagenet_tasks
from methods.derpp import train_derpp_epoch
from methods.bfp import BFPState, get_bfp_hparams, train_bfp_epoch
from methods.bfp_buffer import BalancedReservoirBuffer
from methods.er import train_er_epoch
from methods.er_ace import CosineLinear, ERACEState, train_er_ace_epoch
from methods.sarl import (
    SARLState,
    finalize_sarl_task,
    get_sarl_hparams,
    prepare_semantic_groups,
    scaled_lr_milestones,
    train_sarl_epoch,
)
from methods.replay_buffer import ReservoirBuffer
from methods.rem_dream import run_extra_replay, run_rem_dreaming
from methods.sleep_consolidation import (
    class_balanced_sleep_probabilities,
    sleep_consolidation,
)
from models.resnet import ResNet18
from models.sparse_resnet import SparseResNet18
from utils.diagnostics import (
    build_diagnostic_rows,
    capture_buffer_feature_snapshot,
    capture_test_feature_snapshots,
    evaluate_buffer_accuracy_by_task,
    evaluate_buffer_feature_drift,
    evaluate_ncm_by_task,
    evaluate_test_feature_drift,
)
from utils.logger import save_accuracy_matrix, save_diagnostic_rows, save_json, save_key_value_csv
from utils.paper_metrics import build_paper_metrics, save_paper_metrics
from utils.efficiency import (
    benchmark_inference,
    buffer_storage_stats,
    cuda_memory_stats,
    make_timer,
    model_parameter_stats,
    reset_cuda_peak_memory,
    synchronize,
)
from utils.metrics import evaluate, summarize_accuracy_matrix
from utils.seed import set_seed
from utils.run_naming import make_run_name


def _bool_arg(parser, name, default, help_text):
    parser.add_argument(
        name,
        default=default,
        action=argparse.BooleanOptionalAction,
        help=help_text,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Information-Controlled Dream Expansion (ICDE) for class-incremental learning."
        )
    )
    parser.add_argument("--dataset", choices=["cifar10", "cifar100", "tinyimagenet"], default=DEFAULTS["dataset"])
    parser.add_argument("--method", choices=["er", "derpp", "erace", "sarl", "bfp"], default=DEFAULTS["method"])
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--buffer_size", type=int, default=DEFAULTS["buffer_size"])
    parser.add_argument("--epochs_per_task", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--replay_batch_size", type=int, default=DEFAULTS["replay_batch_size"])
    parser.add_argument("--test_batch_size", type=int, default=DEFAULTS["test_batch_size"])
    parser.add_argument("--num_workers", type=int, default=DEFAULTS["num_workers"])
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--wake_lr_milestones", type=int, nargs="*", default=None,
                        help="Wake MultiStepLR milestones; an empty list disables decay.")
    parser.add_argument("--derpp_alpha", type=float, default=None)
    parser.add_argument("--derpp_beta", type=float, default=None)
    parser.add_argument(
        "--derpp_buffer_policy",
        choices=["one_pass", "paper_repeat"],
        default=None,
        help=(
            "one_pass: insert current-task samples only in the first epoch; "
            "paper_repeat: insert samples in every epoch."
        ),
    )
    parser.add_argument("--cifar100_num_tasks", type=int, default=DEFAULTS["cifar100_num_tasks"])
    parser.add_argument(
        "--tiny_processed_subdir",
        type=str,
        default=DEFAULTS["tiny_processed_subdir"],
        help="Path under data_root containing the 20 processed TinyImageNet storage shards.",
    )
    parser.add_argument(
        "--tiny_num_tasks",
        type=int,
        default=DEFAULTS.get("tiny_num_tasks", 10),
        help="Number of TinyImageNet continual-learning tasks. Final paper protocol: 10 tasks x 20 classes.",
    )

    _bool_arg(
        parser,
        "--erace_use_cosine_classifier",
        None,
        "Use the cosine classifier from the public/original ER-ACE implementation.",
    )
    parser.add_argument(
        "--erace_cosine_scale",
        type=float,
        default=10.0,
        help="Fixed cosine-logit scale used by the ER-ACE classifier.",
    )

    # SARL (ICLR 2025). Dataset-specific defaults come from the public scripts.
    parser.add_argument(
        "--sarl_schedule",
        choices=["unified", "paper"],
        default="unified",
        help=(
            "unified: keep --epochs_per_task and scale SARL LR milestones proportionally; "
            "paper: use the public SARL epoch budget/milestones (20/50/100 for CIFAR10/100/Tiny)."
        ),
    )
    parser.add_argument(
        "--sarl_buffer_policy",
        choices=["one_pass", "paper_repeat"],
        default=None,
        help=(
            "one_pass: same fair reservoir stream policy as the rest of this project; "
            "paper_repeat: insert samples on every epoch as in the public SARL/SCoMMER training loop."
        ),
    )
    _bool_arg(parser, "--sarl_use_scheduler", True, "Use SARL's MultiStep LR schedule (scaled under unified mode).")
    parser.add_argument("--sarl_alpha", type=float, default=None)
    parser.add_argument("--sarl_beta", type=float, default=None)
    parser.add_argument("--sarl_op_weight", type=float, default=None)
    parser.add_argument("--sarl_sim_thresh", type=float, default=None)
    parser.add_argument("--sarl_sm_weight", type=float, default=None)
    parser.add_argument("--sarl_kw", type=float, nargs=4, default=None)
    parser.add_argument("--sarl_warmup_epochs", type=int, default=None)


    # BFP (CVPR 2023). Defaults follow the recent IDER reproduction while
    # gamma/projection optimizer follow the original BFP paper.
    parser.add_argument(
        "--bfp_buffer_policy",
        choices=["paper_brs", "unified_reservoir"],
        default="paper_brs",
        help=(
            "paper_brs: class-balanced reservoir sampling used by BFP; "
            "unified_reservoir: use the same reservoir as ER/DER++ for a strict buffer-policy control."
        ),
    )
    parser.add_argument("--bfp_alpha_distill", type=float, default=None)
    parser.add_argument("--bfp_alpha_ce", type=float, default=None)
    parser.add_argument("--bfp_gamma", type=float, default=1.0)
    parser.add_argument("--bfp_projection_lr", type=float, default=0.1)
    parser.add_argument("--bfp_projection_momentum", type=float, default=0.9)

    parser.add_argument(
        "--sleep_mode",
        choices=[
            "none", "balanced_random", "extra_replay", "rem_random",
            "rem_confidence", "rem_farthest", "rem_si_low", "rem_si_mid", "rem_si_high"
        ],
        default=DEFAULTS["sleep_mode"],
        help=(
            "none: Wake only; balanced_random: class-balanced NREM only; "
            "extra_replay: NREM + update-matched ordinary old-class replay; "
            "rem_random: NREM + randomly selected valid dreams; "
            "rem_confidence: Ablation A, highest-confidence valid dream; "
            "rem_farthest: Ablation C, geometry-only farthest valid dream; "
            "rem_si_low/mid/high: Ablation B, explicit self-information novelty bands."
        ),
    )

    parser.add_argument("--nrem_passes", type=float, default=DEFAULTS["nrem_passes"])
    parser.add_argument("--nrem_batch_size", type=int, default=DEFAULTS["nrem_batch_size"])
    parser.add_argument("--nrem_lr_ratio", type=float, default=None)
    parser.add_argument("--sleep_grad_clip_norm", type=float, default=None, help="Clip NREM/REM gradient norm; <=0 disables.")
    _bool_arg(parser, "--nrem_freeze_bn", DEFAULTS["nrem_freeze_bn"], "Freeze BN running stats during NREM.")

    parser.add_argument("--rem_passes", type=float, default=DEFAULTS["rem_passes"])
    parser.add_argument("--rem_batch_size", type=int, default=DEFAULTS["rem_batch_size"])
    parser.add_argument("--rem_lr_ratio", type=float, default=None)
    _bool_arg(parser, "--rem_freeze_bn", DEFAULTS["rem_freeze_bn"], "Freeze BN running stats during REM/extra replay.")
    parser.add_argument("--rem_candidates_per_source", type=int, default=DEFAULTS["rem_candidates_per_source"])
    parser.add_argument("--rem_gaussian_shrinkage", type=float, default=DEFAULTS["rem_gaussian_shrinkage"])
    parser.add_argument("--rem_var_floor_ratio", type=float, default=DEFAULTS["rem_var_floor_ratio"])
    parser.add_argument("--rem_reference_batch_size", type=int, default=DEFAULTS["rem_reference_batch_size"])

    _bool_arg(parser, "--diagnostics", DEFAULTS["diagnostics"], "Enable buffer accuracy, feature drift and NCM diagnostics.")
    parser.add_argument("--diagnostic_batch_size", type=int, default=DEFAULTS["diagnostic_batch_size"])

    # Efficiency profiling is opt-in because synchronized timing changes GPU
    # execution overlap and diagnostics can otherwise contaminate wall-clock cost.
    _bool_arg(
        parser,
        "--efficiency_profile",
        False,
        "Record synchronized Awake/NREM/REM timing, peak GPU memory and persistent memory statistics.",
    )
    _bool_arg(
        parser,
        "--benchmark_inference",
        False,
        "Measure pure final-model forward latency on real test batches.",
    )
    parser.add_argument("--inference_warmup_batches", type=int, default=5)
    parser.add_argument("--inference_measure_batches", type=int, default=20)
    parser.add_argument("--max_tasks", type=int, default=0, help="Debug only: run only the first N tasks; 0 means all tasks.")
    args = parser.parse_args(argv)
    protocol = paper_protocol(args.dataset, args.method, args.buffer_size)
    explicit_milestones = args.wake_lr_milestones is not None
    for key, value in protocol.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.method == "sarl":
        hp = get_sarl_hparams(args.dataset, args.buffer_size)
        if args.sarl_schedule == "paper":
            args.epochs_per_task = hp.paper_epochs
        if not explicit_milestones:
            args.wake_lr_milestones = (
                list(hp.paper_lr_steps) if args.sarl_schedule == "paper"
                else scaled_lr_milestones(hp, args.epochs_per_task)
            )
        if not args.sarl_use_scheduler:
            args.wake_lr_milestones = []
    return args


def build_tasks(args):
    common = dict(
        data_root=args.data_root,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        download=True,
        run_seed=args.seed,
    )
    if args.dataset == "cifar10":
        return get_split_cifar10_tasks(**common), 10
    if args.dataset == "cifar100":
        return (
            get_split_cifar100_tasks(**common, num_tasks=args.cifar100_num_tasks),
            100,
        )
    tiny_common = dict(common)
    tiny_common.pop("download", None)
    return (
        get_split_tinyimagenet_tasks(
            **tiny_common,
            processed_subdir=args.tiny_processed_subdir,
            num_tasks=args.tiny_num_tasks,
        ),
        200,
    )


def build_optimizer(model, lr):
    return torch.optim.SGD(
        model.parameters(),
        lr=float(lr),
        momentum=0.0,
        weight_decay=0.0,
        nesterov=False,
    )


def evaluate_seen(model, tasks, task_id, device):
    return [evaluate(model, tasks[i]["test_loader"], device) for i in range(task_id + 1)]


def _seen_classes(tasks, last_task_exclusive):
    return [int(c) for task in tasks[:last_task_exclusive] for c in task["classes"]]


def _fc_dict(values):
    return {f"task{i + 1}": float(v) for i, v in enumerate(values)}


def _finite_mean(values):
    values = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(values)) if values else float("nan")


def _run_diagnostics(
    *,
    stage,
    task_id,
    model,
    buffer,
    tasks,
    device,
    eval_transform,
    fc_seen,
    old_buffer_reference,
    old_test_references,
    batch_size,
):
    seen_task_count = task_id + 1
    buffer_acc = evaluate_buffer_accuracy_by_task(
        model=model,
        buffer=buffer,
        device=device,
        eval_transform=eval_transform,
        tasks=tasks,
        seen_task_count=seen_task_count,
        batch_size=batch_size,
    )
    ncm = evaluate_ncm_by_task(
        model=model,
        buffer=buffer,
        tasks=tasks,
        seen_task_count=seen_task_count,
        device=device,
        eval_transform=eval_transform,
        batch_size=batch_size,
    )
    buffer_drift = evaluate_buffer_feature_drift(
        model=model,
        buffer=buffer,
        device=device,
        eval_transform=eval_transform,
        reference=old_buffer_reference,
        tasks=tasks,
        old_task_count=task_id,
        batch_size=batch_size,
    )
    test_drift = evaluate_test_feature_drift(
        model=model,
        tasks=tasks,
        device=device,
        references=old_test_references,
    )
    fc_test = _fc_dict(fc_seen)
    rows = build_diagnostic_rows(
        current_task_id=task_id,
        stage=stage,
        fc_test_by_task=fc_test,
        buffer_acc_by_task=buffer_acc,
        ncm_by_task=ncm["per_task"],
        buffer_drift_by_task=buffer_drift["per_task"],
        test_drift_by_task=test_drift["per_task"],
    )

    old_keys = [f"task{i + 1}" for i in range(task_id)]
    old_buffer_acc = _finite_mean(buffer_acc.get(k, float("nan")) for k in old_keys)
    old_fc = _finite_mean(fc_test.get(k, float("nan")) for k in old_keys)
    old_ncm = _finite_mean(ncm["per_task"].get(k, float("nan")) for k in old_keys)

    summary = {
        "after_task": task_id + 1,
        "stage": stage,
        "fc_test_accuracy_by_task": fc_test,
        "buffer_accuracy_by_task": buffer_acc,
        "ncm_test_accuracy_by_task": ncm["per_task"],
        "old_task_buffer_accuracy_mean": old_buffer_acc,
        "old_task_fc_test_accuracy_mean": old_fc,
        "old_task_buffer_test_gap_mean": old_buffer_acc - old_fc,
        "old_task_ncm_test_accuracy_mean": old_ncm,
        "old_task_ncm_minus_fc_mean": old_ncm - old_fc,
        "buffer_feature_drift": buffer_drift,
        "test_feature_drift": test_drift,
        "test_minus_buffer_feature_drift": (
            float(test_drift["overall_mean"]) - float(buffer_drift["overall_mean"])
            if np.isfinite(float(test_drift["overall_mean"])) and np.isfinite(float(buffer_drift["overall_mean"]))
            else float("nan")
        ),
        "ncm_num_prototype_classes": ncm["num_prototype_classes"],
    }

    print(f"  Diagnostics [{stage}] after task {task_id + 1}:")
    if task_id > 0:
        print(
            f"    old buffer acc={old_buffer_acc:.4f} old FC-test={old_fc:.4f} "
            f"gap={old_buffer_acc - old_fc:+.4f}"
        )
        print(f"    old NCM-test={old_ncm:.4f} NCM-FC={old_ncm - old_fc:+.4f}")
        print(
            f"    feature drift buffer={buffer_drift['overall_mean']:.4f} "
            f"test={test_drift['overall_mean']:.4f} "
            f"test-buffer={summary['test_minus_buffer_feature_drift']:+.4f} "
            f"UID survival={buffer_drift['survival_fraction']:.3f}"
        )
    else:
        print(
            f"    task1 buffer acc={buffer_acc.get('task1', float('nan')):.4f} "
            f"FC-test={fc_test.get('task1', float('nan')):.4f} "
            f"NCM-test={ncm['per_task'].get('task1', float('nan')):.4f}"
        )
    return summary, rows


def _rem_stats_dict(task_id, mode, stats):
    return {
        "task": int(task_id + 1),
        "mode": str(mode),
        "steps": int(stats.steps),
        "loss": float(stats.mean_loss),
        "accuracy": float(stats.mean_accuracy),
        "selected_confidence": float(stats.mean_selected_confidence),
        "selected_relative_self_information": float(stats.mean_selected_relative_si),
        "selected_nn_feature_distance": float(stats.mean_selected_nn_distance),
        "valid_candidate_fraction": float(stats.valid_candidate_fraction),
        "fallback_fraction": float(stats.fallback_fraction),
        "candidates_per_source": float(stats.mean_candidates_per_source),
        "reference_classes": int(stats.reference_classes),
        "reference_min_samples_per_class": float(stats.reference_min_samples_per_class),
        "reference_mean_samples_per_class": float(stats.reference_mean_samples_per_class),
        "reference_max_samples_per_class": float(stats.reference_max_samples_per_class),
        "reference_build_time_sec": float(getattr(stats, "reference_build_time_sec", 0.0)),
        "candidate_generation_time_sec": float(getattr(stats, "candidate_generation_time_sec", 0.0)),
        "candidate_scoring_selection_time_sec": float(getattr(stats, "candidate_scoring_selection_time_sec", 0.0)),
        "dream_update_time_sec": float(getattr(stats, "dream_update_time_sec", 0.0)),
    }


def _sarl_prototype_loader(task, args):
    return DataLoader(
        task["memory_dataset"],
        batch_size=max(64, int(args.batch_size)),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )


def _override_sarl_hparams(hp, args):
    if args.sarl_alpha is not None:
        hp.alpha = float(args.sarl_alpha)
    if args.sarl_beta is not None:
        hp.beta = float(args.sarl_beta)
    if args.sarl_op_weight is not None:
        hp.op_weight = float(args.sarl_op_weight)
    if args.sarl_sim_thresh is not None:
        hp.sim_thresh = float(args.sarl_sim_thresh)
    if args.sarl_sm_weight is not None:
        hp.sm_weight = float(args.sarl_sm_weight)
    if args.sarl_kw is not None:
        hp.kw = tuple(float(v) for v in args.sarl_kw)
    if args.sarl_warmup_epochs is not None:
        hp.warmup_epochs = int(args.sarl_warmup_epochs)
    return hp


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks, num_classes = build_tasks(args)
    if int(getattr(args, "max_tasks", 0)) > 0:
        tasks = tasks[: int(args.max_tasks)]
        print(f"[DEBUG] --max_tasks={args.max_tasks}: truncating run to {len(tasks)} tasks")
    num_tasks = len(tasks)

    sarl_hp = None
    bfp_hp = None
    effective_epochs_per_task = int(args.epochs_per_task)
    if args.method == "sarl":
        sarl_hp = _override_sarl_hparams(get_sarl_hparams(args.dataset, args.buffer_size), args)
        if args.sarl_schedule == "paper":
            effective_epochs_per_task = int(sarl_hp.paper_epochs)
        lr = float(sarl_hp.lr) if args.lr is None else float(args.lr)
    elif args.method == "bfp":
        bfp_hp = get_bfp_hparams(args.dataset, args.buffer_size)
        if args.bfp_alpha_distill is not None:
            bfp_hp.alpha_distill = float(args.bfp_alpha_distill)
        if args.bfp_alpha_ce is not None:
            bfp_hp.alpha_ce = float(args.bfp_alpha_ce)
        bfp_hp.gamma_bfp = float(args.bfp_gamma)
        bfp_hp.projection_lr = float(args.bfp_projection_lr)
        bfp_hp.projection_momentum = float(args.bfp_projection_momentum)
        lr = float(bfp_hp.lr) if args.lr is None else float(args.lr)
    else:
        lr = (0.1 if args.method in {"er", "erace"} else 0.03) if args.lr is None else float(args.lr)

    run_name = make_run_name(
        args.dataset, args.method, args.sleep_mode, args.buffer_size, args.seed,
        tiny_num_tasks=num_tasks if args.dataset == "tinyimagenet" else 10,
    )
    checkpoint_root = Path(args.checkpoint_dir) / run_name
    result_root = Path(args.output_dir) / run_name
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("ICDE: replay-based class-incremental learning")
    print(f"dataset={args.dataset} method={args.method} sleep_mode={args.sleep_mode}")
    print(f"device={device} buffer={args.buffer_size} lr={lr} seed={args.seed} epochs/task={effective_epochs_per_task}")
    if args.dataset == "tinyimagenet":
        print(f"TinyImageNet protocol: {num_tasks} tasks x {num_classes // num_tasks} classes/task")
    print("Wake is unchanged. NREM = balanced replay. REM targets OLD classes only.")
    print(f"Wake LR milestones={args.wake_lr_milestones}")
    print(f"Sleep numerical guard: grad_clip_norm={args.sleep_grad_clip_norm}")
    print("Recommended comparison: Base | +Balanced-NREM | +ExtraReplay | +High-SI REM")
    if args.method == "derpp":
        print(f"DER++ alpha={args.derpp_alpha} beta={args.derpp_beta}")
    if args.method == "erace":
        print(
            f"ER-ACE cosine_classifier={args.erace_use_cosine_classifier} "
            f"scale={args.erace_cosine_scale}"
        )
    if args.method == "sarl":
        print(
            f"SARL schedule={args.sarl_schedule} buffer_policy={args.sarl_buffer_policy} "
            f"alpha={sarl_hp.alpha} beta={sarl_hp.beta} op={sarl_hp.op_weight} "
            f"sim_thresh={sarl_hp.sim_thresh} sm={sarl_hp.sm_weight} kw={sarl_hp.kw}"
        )
    if args.method == "bfp":
        print(
            f"BFP buffer_policy={args.bfp_buffer_policy} alpha_distill={bfp_hp.alpha_distill} "
            f"alpha_ce={bfp_hp.alpha_ce} gamma={bfp_hp.gamma_bfp} "
            f"proj_lr={bfp_hp.projection_lr} proj_mom={bfp_hp.projection_momentum}"
        )
    print("=" * 100)

    if args.method == "sarl":
        model = SparseResNet18(
            num_classes=num_classes,
            kw_percent_on=sarl_hp.kw,
            local=True,
            relu=True,
            apply_kw=(1, 1, 1, 1),
        )
    else:
        model = ResNet18(num_classes=num_classes)
        if args.method == "erace" and args.erace_use_cosine_classifier:
            model.fc = CosineLinear(512, num_classes, scale=args.erace_cosine_scale)
    model = model.to(device)
    if args.method == "bfp" and args.bfp_buffer_policy == "paper_brs":
        buffer = BalancedReservoirBuffer(buffer_size=args.buffer_size, seed=args.seed)
    else:
        buffer = ReservoirBuffer(buffer_size=args.buffer_size, seed=args.seed)
    awake_accuracy_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    accuracy_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    ncm_awake_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    ncm_final_matrix = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
    diagnostics_log = []
    diagnostic_rows = []
    nrem_log = []
    rem_log = []
    erace_state = ERACEState()
    sarl_state = SARLState(num_classes=num_classes) if args.method == "sarl" else None
    sarl_log = []
    bfp_state = BFPState(feature_dim=512) if args.method == "bfp" else None
    bfp_log = []

    # ------------------------------------------------------------------
    # Efficiency profiler.  Synchronized timers are opt-in because CUDA
    # synchronization changes execution overlap and slightly increases runtime.
    # ------------------------------------------------------------------
    efficiency_task_log = []
    parameter_stats = model_parameter_stats(model)
    if args.efficiency_profile and args.diagnostics:
        print(
            "[Efficiency warning] --diagnostics is enabled. NCM/feature-drift analysis "
            "is NOT included in profiled_train_time, but it IS included in end-to-end wall time. "
            "Use --no-diagnostics for the clean efficiency table."
        )
    if args.efficiency_profile:
        reset_cuda_peak_memory(device)
        synchronize(device)
    profile_run_start = time.perf_counter()

    for task_id, task in enumerate(tasks):
        print(f"\n========== TASK {task_id + 1}/{num_tasks} classes={task['classes']} ==========")
        if args.efficiency_profile:
            synchronize(device)
        task_wall_start = time.perf_counter()
        task_awake_time_sec = 0.0
        task_awake_eval_time_sec = 0.0
        task_nrem_time_sec = 0.0
        task_rem_time_sec = 0.0
        task_final_eval_time_sec = 0.0
        old_seen_classes = _seen_classes(tasks, task_id)
        current_seen_classes = _seen_classes(tasks, task_id + 1)

        old_buffer_reference = None
        old_test_references = {}
        if args.diagnostics and task_id > 0:
            old_buffer_reference = capture_buffer_feature_snapshot(
                model=model,
                buffer=buffer,
                device=device,
                eval_transform=task["buffer_eval_transform"],
                old_classes=old_seen_classes,
                batch_size=args.diagnostic_batch_size,
            )
            old_test_references = capture_test_feature_snapshots(
                model=model,
                tasks=tasks,
                old_task_count=task_id,
                device=device,
            )
            print(
                f"Captured references before awake task {task_id + 1}: "
                f"buffer_old={0 if old_buffer_reference is None else old_buffer_reference.uids.numel()} "
                f"test_tasks={len(old_test_references)}"
            )

        awake_timer = make_timer(device, args.efficiency_profile).start()
        optimizer = build_optimizer(model, lr)
        if args.method == "bfp":
            bfp_state.prepare_task(
                device=device,
                projection_lr=bfp_hp.projection_lr,
                projection_momentum=bfp_hp.projection_momentum,
            )
        scheduler = None
        if args.wake_lr_milestones:
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=args.wake_lr_milestones, gamma=0.1
            )
            print(f"  Wake LR milestones={args.wake_lr_milestones}")
        sarl_proto_loader = _sarl_prototype_loader(task, args) if args.method == "sarl" else None

        for epoch in range(effective_epochs_per_task):
            if args.method == "derpp":
                update_buffer = (
                    epoch == 0
                    if args.derpp_buffer_policy == "one_pass"
                    else True
                )
            elif args.method == "sarl":
                update_buffer = (
                    epoch == 0
                    if args.sarl_buffer_policy == "one_pass"
                    else True
                )
            else:
                update_buffer = epoch == 0

            if args.method == "er":
                loss, train_acc = train_er_epoch(
                    model=model,
                    loader=task["train_loader"],
                    buffer=buffer,
                    optimizer=optimizer,
                    device=device,
                    replay_batch_size=args.replay_batch_size,
                    replay_transform=task["replay_transform"],
                    update_buffer=update_buffer,
                )
            elif args.method == "erace":
                erace_stats = train_er_ace_epoch(
                    model=model,
                    loader=task["train_loader"],
                    buffer=buffer,
                    optimizer=optimizer,
                    device=device,
                    replay_batch_size=args.replay_batch_size,
                    replay_transform=task["replay_transform"],
                    state=erace_state,
                    task_id=task_id,
                    update_buffer=update_buffer,
                )
                loss = erace_stats["loss"]
                train_acc = erace_stats["train_accuracy"]
            elif args.method == "bfp":
                bfp_stats = train_bfp_epoch(
                    model=model,
                    loader=task["train_loader"],
                    buffer=buffer,
                    optimizer=optimizer,
                    device=device,
                    replay_batch_size=args.replay_batch_size,
                    replay_transform=task["replay_transform"],
                    state=bfp_state,
                    alpha_distill=bfp_hp.alpha_distill,
                    alpha_ce=bfp_hp.alpha_ce,
                    gamma_bfp=bfp_hp.gamma_bfp,
                    update_buffer=update_buffer,
                )
                loss = bfp_stats["loss"]
                train_acc = bfp_stats["train_accuracy"]
            elif args.method == "sarl":
                sarl_stats = train_sarl_epoch(
                    model=model,
                    loader=task["train_loader"],
                    buffer=buffer,
                    optimizer=optimizer,
                    device=device,
                    replay_batch_size=args.replay_batch_size,
                    replay_transform=task["replay_transform"],
                    state=sarl_state,
                    current_classes=task["classes"],
                    task_id=task_id,
                    epoch_idx=epoch,
                    hp=sarl_hp,
                    update_buffer=update_buffer,
                )
                loss = sarl_stats["loss"]
                train_acc = sarl_stats["train_accuracy"]

                # The public SARL code evaluates semantic groups after its warm-up
                # epoch and applies the semantic loss on subsequent epochs.
                if task_id > 0 and epoch == int(sarl_hp.warmup_epochs):
                    groups = prepare_semantic_groups(
                        model=model,
                        state=sarl_state,
                        current_loader=sarl_proto_loader,
                        current_classes=task["classes"],
                        device=device,
                        sim_thresh=sarl_hp.sim_thresh,
                    )
                    print(f"  SARL semantic groups after warmup: {groups}")
            else:
                loss, train_acc = train_derpp_epoch(
                    model=model,
                    loader=task["train_loader"],
                    buffer=buffer,
                    optimizer=optimizer,
                    device=device,
                    replay_batch_size=args.replay_batch_size,
                    replay_transform=task["replay_transform"],
                    alpha=args.derpp_alpha,
                    beta=args.derpp_beta,
                    update_buffer=update_buffer,
                )
            if scheduler is not None:
                scheduler.step()
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == effective_epochs_per_task:
                extra = ""
                if args.method == "sarl":
                    c = sarl_stats["components"]
                    extra = (f" replayCE={c['replay_ce']:.3f} traj={c['logit']:.3f} "
                             f"old={c['old_consistency']:.3f} proto={c['prototype']:.3f} sem={c['semantic']:.4f}")
                elif args.method == "bfp":
                    c = bfp_stats["components"]
                    extra = (f" replayCE={c['replay_ce']:.3f} oldLogit={c['logit']:.3f} "
                             f"bfp={c['bfp']:.4f}")
                print(
                    f"task={task_id + 1} epoch={epoch + 1}/{effective_epochs_per_task} "
                    f"loss={loss:.4f} train_acc={train_acc:.4f} buffer={len(buffer)}/{buffer.buffer_size}{extra}"
                )

        task_awake_time_sec = float(awake_timer.stop())
        awake_eval_timer = make_timer(device, args.efficiency_profile).start()
        awake_seen = evaluate_seen(model, tasks, task_id, device)
        task_awake_eval_time_sec = float(awake_eval_timer.stop())
        for eval_id, acc in enumerate(awake_seen):
            awake_accuracy_matrix[task_id, eval_id] = acc
        print(f"Awake after task {task_id + 1}: seen={np.round(awake_seen, 4).tolist()} avg={np.mean(awake_seen):.4f}")

        if args.diagnostics:
            diag_awake, rows = _run_diagnostics(
                stage="awake",
                task_id=task_id,
                model=model,
                buffer=buffer,
                tasks=tasks,
                device=device,
                eval_transform=task["buffer_eval_transform"],
                fc_seen=awake_seen,
                old_buffer_reference=old_buffer_reference,
                old_test_references=old_test_references,
                batch_size=args.diagnostic_batch_size,
            )
            diagnostics_log.append(diag_awake)
            diagnostic_rows.extend(rows)
            for eval_id in range(task_id + 1):
                ncm_awake_matrix[task_id, eval_id] = diag_awake["ncm_test_accuracy_by_task"].get(f"task{eval_id + 1}", np.nan)

        # ---------------------------------------------------------------
        # NREM: identical class-balanced replay for every sleep-enabled run.
        # ---------------------------------------------------------------
        if args.sleep_mode != "none":
            sampling_probabilities = class_balanced_sleep_probabilities(buffer)
            nrem_timer = make_timer(device, args.efficiency_profile).start()
            nrem_stats = sleep_consolidation(
                model=model,
                buffer=buffer,
                device=device,
                replay_transform=task["replay_transform"],
                sampling_probabilities=sampling_probabilities,
                base_lr=lr,
                batch_size=args.nrem_batch_size,
                sleep_passes=args.nrem_passes,
                sleep_lr_ratio=args.nrem_lr_ratio,
                freeze_bn=args.nrem_freeze_bn,
                grad_clip_norm=args.sleep_grad_clip_norm,
            )
            task_nrem_time_sec = float(nrem_timer.stop())
            nrem_log.append({
                "task": task_id + 1,
                "steps": nrem_stats.steps,
                "loss": nrem_stats.mean_loss,
                "ce_loss": nrem_stats.mean_ce_loss,
                "accuracy": nrem_stats.mean_accuracy,
            })
            print(
                f"NREM task={task_id + 1}: steps={nrem_stats.steps} "
                f"ce={nrem_stats.mean_ce_loss:.4f} acc={nrem_stats.mean_accuracy:.4f}"
            )

        # ---------------------------------------------------------------
        # REM or update-matched replay on old classes.
        # ---------------------------------------------------------------
        if args.sleep_mode == "extra_replay":
            rem_timer = make_timer(device, args.efficiency_profile).start()
            stats = run_extra_replay(
                model=model,
                buffer=buffer,
                device=device,
                replay_transform=task["replay_transform"],
                old_classes=old_seen_classes,
                base_lr=lr,
                batch_size=args.rem_batch_size,
                passes=args.rem_passes,
                lr_ratio=args.rem_lr_ratio,
                freeze_bn=args.rem_freeze_bn,
                seed=args.seed + 1000 * (task_id + 1),
                grad_clip_norm=args.sleep_grad_clip_norm,
            )
            task_rem_time_sec = float(rem_timer.stop())
            rem_log.append(_rem_stats_dict(task_id, args.sleep_mode, stats))
            print(f"Extra replay task={task_id + 1}: steps={stats.steps} ce={stats.mean_loss:.4f} acc={stats.mean_accuracy:.4f}")

        elif args.sleep_mode in {
            "rem_random", "rem_confidence", "rem_farthest",
            "rem_si_low", "rem_si_mid", "rem_si_high"
        }:
            rem_timer = make_timer(device, args.efficiency_profile).start()
            stats = run_rem_dreaming(
                model=model,
                buffer=buffer,
                device=device,
                eval_transform=task["buffer_eval_transform"],
                dream_transform=task["rem_transform"],
                old_classes=old_seen_classes,
                base_lr=lr,
                batch_size=args.rem_batch_size,
                passes=args.rem_passes,
                lr_ratio=args.rem_lr_ratio,
                freeze_bn=args.rem_freeze_bn,
                candidates_per_source=args.rem_candidates_per_source,
                gaussian_shrinkage=args.rem_gaussian_shrinkage,
                var_floor_ratio=args.rem_var_floor_ratio,
                reference_batch_size=args.rem_reference_batch_size,
                mode=args.sleep_mode,
                seed=args.seed + 1000 * (task_id + 1),
                profile_timing=args.efficiency_profile,
                grad_clip_norm=args.sleep_grad_clip_norm,
            )
            task_rem_time_sec = float(rem_timer.stop())
            rem_log.append(_rem_stats_dict(task_id, args.sleep_mode, stats))
            print(
                f"REM task={task_id + 1} mode={args.sleep_mode}: steps={stats.steps} "
                f"ce={stats.mean_loss:.4f} acc={stats.mean_accuracy:.4f} "
                f"valid={stats.valid_candidate_fraction:.3f} fallback={stats.fallback_fraction:.3f}"
            )
            if stats.steps > 0:
                print(
                    f"  selected SI={stats.mean_selected_relative_si:.4f} "
                    f"NN-distance={stats.mean_selected_nn_distance:.4f} "
                    f"confidence={stats.mean_selected_confidence:.4f}"
                )
                print(
                    f"  REM reference count/class min={stats.reference_min_samples_per_class:.1f} "
                    f"mean={stats.reference_mean_samples_per_class:.1f} "
                    f"max={stats.reference_max_samples_per_class:.1f}"
                )

        if args.method == "sarl":
            committed = finalize_sarl_task(
                model=model,
                state=sarl_state,
                current_loader=sarl_proto_loader,
                current_classes=task["classes"],
                device=device,
            )
            sarl_log.append({
                "task": int(task_id + 1),
                "learned_classes": sorted(int(c) for c in sarl_state.learned_classes),
                "committed_classes": sorted(int(c) for c in committed.keys()),
                "positive_groups": {str(k): sorted(int(v) for v in vals) for k, vals in sarl_state.positive_groups.items() if int(k) in task["classes"]},
            })

        if args.method == "bfp":
            proj_weight_norm = float("nan")
            proj_bias_norm = float("nan")
            if bfp_state.projection is not None:
                with torch.no_grad():
                    proj_weight_norm = float(bfp_state.projection.weight.norm().item())
                    if bfp_state.projection.bias is not None:
                        proj_bias_norm = float(bfp_state.projection.bias.norm().item())
            bfp_log.append({
                "task": int(task_id + 1),
                "projection_weight_norm": proj_weight_norm,
                "projection_bias_norm": proj_bias_norm,
                "alpha_distill": float(bfp_hp.alpha_distill),
                "alpha_ce": float(bfp_hp.alpha_ce),
                "gamma_bfp": float(bfp_hp.gamma_bfp),
            })
            bfp_state.commit_task(model)

        final_eval_timer = make_timer(device, args.efficiency_profile).start()
        final_seen = evaluate_seen(model, tasks, task_id, device)
        task_final_eval_time_sec = float(final_eval_timer.stop())
        for eval_id, acc in enumerate(final_seen):
            accuracy_matrix[task_id, eval_id] = acc
        print(f"After task {task_id + 1}: seen={np.round(final_seen, 4).tolist()} avg={np.mean(final_seen):.4f}")

        if args.diagnostics:
            if args.sleep_mode == "none":
                diag_final = diagnostics_log[-1]
            else:
                diag_final, rows = _run_diagnostics(
                    stage="post_sleep",
                    task_id=task_id,
                    model=model,
                    buffer=buffer,
                    tasks=tasks,
                    device=device,
                    eval_transform=task["buffer_eval_transform"],
                    fc_seen=final_seen,
                    old_buffer_reference=old_buffer_reference,
                    old_test_references=old_test_references,
                    batch_size=args.diagnostic_batch_size,
                )
                diagnostics_log.append(diag_final)
                diagnostic_rows.extend(rows)
            for eval_id in range(task_id + 1):
                ncm_final_matrix[task_id, eval_id] = diag_final["ncm_test_accuracy_by_task"].get(f"task{eval_id + 1}", np.nan)

        if args.efficiency_profile:
            synchronize(device)
        task_total_wall_time_sec = float(time.perf_counter() - task_wall_start)
        task_profile = {
            "task": int(task_id + 1),
            "awake_train_time_sec": float(task_awake_time_sec),
            "awake_eval_time_sec": float(task_awake_eval_time_sec),
            "nrem_time_sec": float(task_nrem_time_sec),
            "rem_time_sec": float(task_rem_time_sec),
            "sleep_time_sec": float(task_nrem_time_sec + task_rem_time_sec),
            "profiled_train_time_sec": float(task_awake_time_sec + task_nrem_time_sec + task_rem_time_sec),
            "final_eval_time_sec": float(task_final_eval_time_sec),
            "task_wall_time_sec_excluding_checkpoint_save": float(task_total_wall_time_sec),
        }
        if args.efficiency_profile and torch.cuda.is_available() and device.type == "cuda":
            task_profile["gpu_peak_allocated_mb_so_far"] = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
            task_profile["gpu_peak_reserved_mb_so_far"] = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2)
        efficiency_task_log.append(task_profile)

        torch.save(
            {
                "task_id": task_id + 1,
                "model_state_dict": model.state_dict(),
                "buffer_state_dict": buffer.state_dict(),
                "args": vars(args),
                "lr": lr,
                "classes_seen": current_seen_classes,
                "sarl_prototypes": None if sarl_state is None else sarl_state.prototypes.clone(),
                "sarl_learned_classes": None if sarl_state is None else sorted(sarl_state.learned_classes),
                "bfp_projection_state_dict": None if bfp_state is None or bfp_state.projection is None else bfp_state.projection.state_dict(),
            },
            checkpoint_root / f"task_{task_id + 1}.pt",
        )

    save_accuracy_matrix(awake_accuracy_matrix, result_root / "awake_accuracy_matrix.csv")
    save_accuracy_matrix(accuracy_matrix, result_root / "accuracy_matrix.csv")
    save_accuracy_matrix(ncm_awake_matrix, result_root / "ncm_awake_accuracy_matrix.csv")
    save_accuracy_matrix(ncm_final_matrix, result_root / "ncm_accuracy_matrix.csv")
    if args.diagnostics:
        save_diagnostic_rows(diagnostic_rows, result_root / "diagnostics_by_task.csv")

    metrics = summarize_accuracy_matrix(accuracy_matrix)
    awake_metrics = summarize_accuracy_matrix(awake_accuracy_matrix)
    ncm_metrics = summarize_accuracy_matrix(ncm_final_matrix)

    # ------------------------------------------------------------------
    # Final efficiency report.  Training peak GPU memory is captured before
    # the optional inference benchmark so the two measurements stay separate.
    # ------------------------------------------------------------------
    efficiency_summary = None
    if args.efficiency_profile or args.benchmark_inference:
        if args.efficiency_profile:
            synchronize(device)
        run_wall_time_sec = float(time.perf_counter() - profile_run_start)
        gpu_stats = cuda_memory_stats(device) if args.efficiency_profile else {}
        buffer_stats = buffer_storage_stats(buffer)

        awake_total = float(sum(row["awake_train_time_sec"] for row in efficiency_task_log))
        nrem_total = float(sum(row["nrem_time_sec"] for row in efficiency_task_log))
        rem_total = float(sum(row["rem_time_sec"] for row in efficiency_task_log))
        profiled_train_total = float(awake_total + nrem_total + rem_total)
        sleep_total = float(nrem_total + rem_total)

        # High-SI's selection-specific cost excludes the final dream update,
        # which Extra Replay also pays in the form of an SGD update.
        reference_time = float(sum(float(row.get("reference_build_time_sec", 0.0)) for row in rem_log))
        candidate_generation_time = float(sum(float(row.get("candidate_generation_time_sec", 0.0)) for row in rem_log))
        candidate_selection_time = float(sum(float(row.get("candidate_scoring_selection_time_sec", 0.0)) for row in rem_log))
        dream_update_time = float(sum(float(row.get("dream_update_time_sec", 0.0)) for row in rem_log))
        highsi_selection_overhead_time = float(reference_time + candidate_generation_time + candidate_selection_time)

        inference_stats = {}
        if args.benchmark_inference:
            inference_stats = benchmark_inference(
                model=model,
                tasks=tasks,
                device=device,
                warmup_batches=args.inference_warmup_batches,
                measure_batches=args.inference_measure_batches,
            )

        efficiency_summary = {
            "dataset": args.dataset,
            "method": args.method,
            "sleep_mode": args.sleep_mode,
            "buffer_size": int(args.buffer_size),
            "seed": int(args.seed),
            "diagnostics_enabled": bool(args.diagnostics),
            "efficiency_profile_enabled": bool(args.efficiency_profile),
            "end_to_end_wall_time_sec_before_inference": run_wall_time_sec,
            "profiled_train_time_sec": profiled_train_total,
            "awake_train_time_sec": awake_total,
            "nrem_time_sec": nrem_total,
            "rem_time_sec": rem_total,
            "sleep_time_sec": sleep_total,
            "sleep_over_awake_ratio": (sleep_total / awake_total if awake_total > 0 else float("nan")),
            "reference_build_time_sec": reference_time,
            "candidate_generation_time_sec": candidate_generation_time,
            "candidate_scoring_selection_time_sec": candidate_selection_time,
            "highsi_selection_overhead_time_sec": highsi_selection_overhead_time,
            "dream_update_time_sec": dream_update_time,
            # Dream references/candidates are ephemeral and are not stored across tasks.
            "highsi_additional_persistent_bytes": 0,
            "highsi_additional_persistent_mb": 0.0,
            **parameter_stats,
            **buffer_stats,
            **gpu_stats,
            **inference_stats,
            "task_breakdown": efficiency_task_log,
        }
        save_json(efficiency_summary, result_root / "efficiency.json")
        # CSV contains only scalar fields; task_breakdown is retained in JSON.
        efficiency_csv = {k: v for k, v in efficiency_summary.items() if k != "task_breakdown"}
        save_key_value_csv(efficiency_csv, result_root / "efficiency.csv")

        print("\nEfficiency summary:")
        print(
            f"  profiled train={profiled_train_total:.2f}s "
            f"awake={awake_total:.2f}s NREM={nrem_total:.2f}s REM={rem_total:.2f}s"
        )
        if args.sleep_mode.startswith("rem_"):
            print(
                f"  High-SI internals: reference={reference_time:.2f}s "
                f"candidate_gen={candidate_generation_time:.2f}s "
                f"score/select={candidate_selection_time:.2f}s update={dream_update_time:.2f}s"
            )
        if gpu_stats:
            print(
                f"  peak GPU allocated={gpu_stats['peak_gpu_allocated_mb']:.1f} MB "
                f"reserved={gpu_stats['peak_gpu_reserved_mb']:.1f} MB"
            )
        print(f"  persistent replay buffer={buffer_stats['buffer_storage_mb']:.2f} MB")
        if inference_stats:
            print(
                f"  inference={inference_stats['inference_ms_per_image']:.4f} ms/image "
                f"({inference_stats['inference_images_per_sec']:.1f} images/s)"
            )

    save_json(
        {
            "run_name": run_name,
            "args": vars(args),
            "lr": lr,
            "final_metrics": metrics,
            "awake_metrics": awake_metrics,
            "ncm_final_metrics": ncm_metrics,
            "nrem_log": nrem_log,
            "rem_log": rem_log,
            "erace_seen_so_far": sorted(erace_state.seen_so_far),
            "sarl_hparams": None if sarl_hp is None else vars(sarl_hp),
            "sarl_schedule": None if args.method != "sarl" else args.sarl_schedule,
            "effective_epochs_per_task": effective_epochs_per_task,
            "sarl_log": sarl_log,
            "bfp_hparams": None if bfp_hp is None else vars(bfp_hp),
            "bfp_buffer_policy": None if args.method != "bfp" else args.bfp_buffer_policy,
            "bfp_log": bfp_log,
            "diagnostics_log": diagnostics_log,
            "efficiency": efficiency_summary,
        },
        result_root / "summary.json",
    )

    # Stable, flat export for MATLAB/Word paper production.  This is the file
    # to open when only final scalar results are needed.
    paper_metrics = build_paper_metrics(
        args=args,
        lr=lr,
        num_tasks=num_tasks,
        effective_epochs_per_task=effective_epochs_per_task,
        final_metrics=metrics,
        ncm_metrics=ncm_metrics,
        nrem_log=nrem_log,
        rem_log=rem_log,
        diagnostics_log=diagnostics_log,
        efficiency_summary=efficiency_summary,
        result_dir=result_root,
    )
    save_paper_metrics(
        paper_metrics,
        result_root / "paper_metrics.csv",
        result_root / "paper_metrics.json",
    )

    torch.save(model.state_dict(), result_root / "final_model.pt")

    print("\nFinal FC accuracy matrix:")
    print(accuracy_matrix)
    print(f"Final FC metrics: {metrics}")
    if args.diagnostics:
        print("\nFinal NCM accuracy matrix:")
        print(ncm_final_matrix)
        print(f"Final NCM metrics: {ncm_metrics}")
    print(f"Results: {result_root}")
    print(f"Checkpoints: {checkpoint_root}")


if __name__ == "__main__":
    main()
