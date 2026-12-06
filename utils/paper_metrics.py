from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def _finite_mean(values: Iterable[Any]) -> float:
    xs = []
    for value in values:
        if value is None:
            continue
        try:
            x = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            xs.append(x)
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _finite_sum(values: Iterable[Any]) -> float:
    total = 0.0
    found = False
    for value in values:
        if value is None:
            continue
        try:
            x = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            total += x
            found = True
    return float(total) if found else 0.0


def _metric(metrics: Optional[Dict[str, Any]], key: str) -> float:
    if not metrics:
        return float("nan")
    value = metrics.get(key, float("nan"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _final_diagnostic(diagnostics_log):
    if not diagnostics_log:
        return {}
    try:
        last_task = max(int(row.get("after_task", -1)) for row in diagnostics_log)
    except ValueError:
        return {}
    candidates = [row for row in diagnostics_log if int(row.get("after_task", -1)) == last_task]
    priority = {"post_sleep": 3, "final": 3, "awake": 1}
    if not candidates:
        return {}
    return max(candidates, key=lambda row: priority.get(str(row.get("stage", "")), 0))


def build_paper_metrics(
    *,
    args,
    lr: float,
    num_tasks: int,
    effective_epochs_per_task: int,
    final_metrics: Dict[str, Any],
    ncm_metrics: Dict[str, Any],
    nrem_log,
    rem_log,
    diagnostics_log,
    efficiency_summary: Optional[Dict[str, Any]],
    result_dir,
) -> Dict[str, Any]:
    d = _final_diagnostic(diagnostics_log)
    bfd = d.get("buffer_feature_drift", {}) if isinstance(d, dict) else {}
    tfd = d.get("test_feature_drift", {}) if isinstance(d, dict) else {}

    row = {
        # Identity / protocol
        "dataset": str(args.dataset),
        "method": str(args.method),
        "sleep_mode": str(args.sleep_mode),
        "buffer_size": int(args.buffer_size),
        "seed": int(args.seed),
        "num_tasks": int(num_tasks),
        "classes_per_task": int(200 // num_tasks) if str(args.dataset) == "tinyimagenet" else (int(100 // num_tasks) if str(args.dataset) == "cifar100" else int(10 // num_tasks)),
        "epochs_per_task": int(effective_epochs_per_task),
        "batch_size": int(args.batch_size),
        "replay_batch_size": int(args.replay_batch_size),
        "lr": float(lr),
        # Main paper metrics
        "fc_average_accuracy": _metric(final_metrics, "average_accuracy"),
        "fc_forgetting": _metric(final_metrics, "forgetting"),
        "fc_bwt": _metric(final_metrics, "bwt"),
        "ncm_average_accuracy": _metric(ncm_metrics, "average_accuracy"),
        "ncm_forgetting": _metric(ncm_metrics, "forgetting"),
        "ncm_bwt": _metric(ncm_metrics, "bwt"),
        # Sleep workload / REM mechanism
        "nrem_steps_total": int(round(_finite_sum(x.get("steps") for x in nrem_log))),
        "rem_steps_total": int(round(_finite_sum(x.get("steps") for x in rem_log))),
        "rem_selected_si_mean": _finite_mean(x.get("selected_relative_self_information") for x in rem_log),
        "rem_selected_nn_distance_mean": _finite_mean(x.get("selected_nn_feature_distance") for x in rem_log),
        "rem_selected_confidence_mean": _finite_mean(x.get("selected_confidence") for x in rem_log),
        "rem_valid_candidate_fraction_mean": _finite_mean(x.get("valid_candidate_fraction") for x in rem_log),
        "rem_fallback_fraction_mean": _finite_mean(x.get("fallback_fraction") for x in rem_log),
        "rem_reference_samples_per_class_mean": _finite_mean(x.get("reference_mean_samples_per_class") for x in rem_log),
        # Coverage-gap / representation diagnostics (NaN when diagnostics are disabled)
        "old_buffer_accuracy_mean": float(d.get("old_task_buffer_accuracy_mean", float("nan"))) if d else float("nan"),
        "old_fc_test_accuracy_mean": float(d.get("old_task_fc_test_accuracy_mean", float("nan"))) if d else float("nan"),
        "buffer_test_gap": float(d.get("old_task_buffer_test_gap_mean", float("nan"))) if d else float("nan"),
        "old_ncm_test_accuracy_mean": float(d.get("old_task_ncm_test_accuracy_mean", float("nan"))) if d else float("nan"),
        "ncm_minus_fc": float(d.get("old_task_ncm_minus_fc_mean", float("nan"))) if d else float("nan"),
        "buffer_feature_drift": float(bfd.get("overall_mean", float("nan"))) if isinstance(bfd, dict) else float("nan"),
        "test_feature_drift": float(tfd.get("overall_mean", float("nan"))) if isinstance(tfd, dict) else float("nan"),
        "test_minus_buffer_drift": float(d.get("test_minus_buffer_feature_drift", float("nan"))) if d else float("nan"),
        "buffer_uid_survival_fraction": float(bfd.get("survival_fraction", float("nan"))) if isinstance(bfd, dict) else float("nan"),
        "result_dir": str(result_dir),
    }

    # Efficiency metrics.  Keep stable columns even for non-profiled runs.
    efficiency_keys = [
        "end_to_end_wall_time_sec_before_inference",
        "profiled_train_time_sec",
        "awake_train_time_sec",
        "nrem_time_sec",
        "rem_time_sec",
        "sleep_time_sec",
        "sleep_over_awake_ratio",
        "reference_build_time_sec",
        "candidate_generation_time_sec",
        "candidate_scoring_selection_time_sec",
        "highsi_selection_overhead_time_sec",
        "dream_update_time_sec",
        "model_parameters",
        "model_parameter_mb",
        "buffer_storage_mb",
        "highsi_additional_persistent_mb",
        "peak_gpu_allocated_mb",
        "peak_gpu_reserved_mb",
        "inference_ms_per_image",
        "inference_images_per_sec",
    ]
    for key in efficiency_keys:
        value = (efficiency_summary or {}).get(key, float("nan"))
        try:
            row[key] = float(value)
        except (TypeError, ValueError):
            row[key] = float("nan")

    # Convenience percentage-point columns for direct copy into MATLAB/Word.
    # Raw 0-1 metrics above are retained as the canonical values.
    percent_sources = {
        "fc_average_accuracy_pct": "fc_average_accuracy",
        "fc_forgetting_pct": "fc_forgetting",
        "fc_bwt_pct": "fc_bwt",
        "ncm_average_accuracy_pct": "ncm_average_accuracy",
        "ncm_forgetting_pct": "ncm_forgetting",
        "ncm_bwt_pct": "ncm_bwt",
        "old_buffer_accuracy_pct": "old_buffer_accuracy_mean",
        "old_fc_test_accuracy_pct": "old_fc_test_accuracy_mean",
        "buffer_test_gap_pct": "buffer_test_gap",
        "old_ncm_test_accuracy_pct": "old_ncm_test_accuracy_mean",
        "ncm_minus_fc_pct": "ncm_minus_fc",
    }
    for out_key, src_key in percent_sources.items():
        value = row.get(src_key, float("nan"))
        row[out_key] = float(value * 100.0) if isinstance(value, (int, float)) and math.isfinite(float(value)) else float("nan")
    return row


def save_paper_metrics(row: Dict[str, Any], csv_path, json_path):
    csv_path = Path(csv_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, ensure_ascii=False, allow_nan=True)
