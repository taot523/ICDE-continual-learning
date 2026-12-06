from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

from utils.run_naming import make_run_name


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Run the clean efficiency benchmark: Base vs Extra Replay vs High-SI REM. "
            "Diagnostics are disabled automatically so NCM/feature-drift analysis does not contaminate timing."
        )
    )
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "tinyimagenet"], default="cifar100")
    p.add_argument("--method", choices=["er", "derpp", "erace", "sarl", "bfp"], default="er")
    p.add_argument("--buffer_size", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--modes", nargs="+", default=["none", "extra_replay", "rem_si_high"])
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--output_dir", type=str, default="./results")
    p.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    p.add_argument("--tiny_processed_subdir", type=str, default="TINYIMG/processed")
    p.add_argument("--epochs_per_task", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--replay_batch_size", type=int, default=32)
    p.add_argument("--test_batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=0, help="Use 0 for stable/reproducible efficiency profiling; multiprocessing DataLoader workers can cause native SIGSEGV/SHM failures in long benchmark sweeps.")
    p.add_argument("--inference_warmup_batches", type=int, default=5)
    p.add_argument("--inference_measure_batches", type=int, default=20)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False, help="Skip a run when both efficiency.csv and summary.json already exist.")
    return p.parse_args()


def _read_single_row_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def _float(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    main_py = root / "main.py"
    out_root = Path(args.output_dir).resolve()

    rows = []
    for seed in args.seeds:
        for mode in args.modes:
            cmd = [
                sys.executable, str(main_py),
                "--dataset", args.dataset,
                "--method", args.method,
                "--buffer_size", str(args.buffer_size),
                "--batch_size", str(args.batch_size),
                "--replay_batch_size", str(args.replay_batch_size),
                "--test_batch_size", str(args.test_batch_size),
                "--num_workers", str(args.num_workers),
                "--seed", str(seed),
                "--sleep_mode", mode,
                "--data_root", str(Path(args.data_root).resolve()),
                "--output_dir", str(out_root),
                "--checkpoint_dir", str(Path(args.checkpoint_dir).resolve()),
                "--tiny_processed_subdir", args.tiny_processed_subdir,
                "--no-diagnostics",
                "--efficiency_profile",
                "--benchmark_inference",
                "--inference_warmup_batches", str(args.inference_warmup_batches),
                "--inference_measure_batches", str(args.inference_measure_batches),
            ]
            if args.epochs_per_task is not None:
                cmd.extend(["--epochs_per_task", str(args.epochs_per_task)])
            run_name = make_run_name(args.dataset, args.method, mode, args.buffer_size, seed)
            result_dir = out_root / run_name
            efficiency_csv = result_dir / "efficiency.csv"
            summary_json = result_dir / "summary.json"

            if args.resume and efficiency_csv.exists() and summary_json.exists():
                print(f"\n>>> SKIP completed: {run_name}", flush=True)
            else:
                print("\n>>> ", " ".join(cmd), flush=True)
                env = os.environ.copy()
                # If a native library crashes, Python prints the active Python stacks
                # before termination. This is useful for diagnosing CUDA/DataLoader issues.
                env.setdefault("PYTHONFAULTHANDLER", "1")
                proc = subprocess.run(cmd, cwd=root, check=False, env=env)
                if proc.returncode != 0:
                    if proc.returncode < 0:
                        sig = -proc.returncode
                        sig_name = signal.Signals(sig).name if sig in [s.value for s in signal.Signals] else f"SIG{sig}"
                        hint = ""
                        if sig in (signal.SIGSEGV, signal.SIGBUS):
                            hint = (
                                " Native DataLoader/CUDA crash detected. For efficiency profiling, "
                                "rerun ALL compared modes with --num_workers 0. "
                                "Also check `df -h /dev/shm` and kernel logs if the crash persists."
                            )
                        raise RuntimeError(f"Child run {run_name} died from {sig_name}.{hint}")
                    raise subprocess.CalledProcessError(proc.returncode, cmd)

            eff = _read_single_row_csv(efficiency_csv)
            with (result_dir / "summary.json").open("r", encoding="utf-8") as f:
                summary = json.load(f)
            final = summary.get("final_metrics", {})

            row = dict(eff)
            row["fc_average_accuracy"] = final.get("average_accuracy", float("nan"))
            row["forgetting"] = final.get("forgetting", float("nan"))
            row["bwt"] = final.get("bwt", float("nan"))
            row["result_dir"] = str(result_dir)
            rows.append(row)

    # Add within-seed overheads relative to Base and update-matched Extra Replay.
    by_seed = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), {})[row["sleep_mode"]] = row
    for seed, modes in by_seed.items():
        base = modes.get("none")
        extra = modes.get("extra_replay")
        for mode, row in modes.items():
            t = _float(row, "profiled_train_time_sec")
            peak = _float(row, "peak_gpu_allocated_mb")
            if base is not None:
                t0 = _float(base, "profiled_train_time_sec")
                p0 = _float(base, "peak_gpu_allocated_mb")
                row["train_time_over_base_pct"] = 100.0 * (t - t0) / t0 if t0 > 0 else float("nan")
                row["peak_gpu_over_base_pct"] = 100.0 * (peak - p0) / p0 if p0 > 0 else float("nan")
            else:
                row["train_time_over_base_pct"] = float("nan")
                row["peak_gpu_over_base_pct"] = float("nan")
            if extra is not None:
                te = _float(extra, "profiled_train_time_sec")
                row["train_time_over_extra_pct"] = 100.0 * (t - te) / te if te > 0 else float("nan")
            else:
                row["train_time_over_extra_pct"] = float("nan")

    summary_dir = out_root / f"efficiency_benchmark_{args.dataset}_{args.method}_m{args.buffer_size}"
    summary_dir.mkdir(parents=True, exist_ok=True)
    csv_path = summary_dir / "efficiency_summary.csv"
    fields = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Compact per-mode mean/std for the paper table.
    numeric_keys = [
        "fc_average_accuracy",
        "forgetting",
        "profiled_train_time_sec",
        "awake_train_time_sec",
        "nrem_time_sec",
        "rem_time_sec",
        "sleep_time_sec",
        "sleep_over_awake_ratio",
        "highsi_selection_overhead_time_sec",
        "peak_gpu_allocated_mb",
        "buffer_storage_mb",
        "inference_ms_per_image",
        "train_time_over_base_pct",
        "train_time_over_extra_pct",
        "peak_gpu_over_base_pct",
    ]
    compact = {}
    for mode in args.modes:
        mode_rows = [r for r in rows if r["sleep_mode"] == mode]
        compact[mode] = {}
        for key in numeric_keys:
            vals = [_float(r, key) for r in mode_rows]
            vals = [v for v in vals if math.isfinite(v)]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1) if len(vals) > 1 else float("nan")
            compact[mode][key] = {"mean": mean, "std": math.sqrt(var) if len(vals) > 1 else None, "n": len(vals)}
    json_path = summary_dir / "efficiency_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"runs": rows, "aggregate": compact}, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print("\nPaper-table fields to use:")
    print("  fc_average_accuracy | profiled_train_time_sec | train_time_over_base_pct")
    print("  rem_time_sec | highsi_selection_overhead_time_sec | peak_gpu_allocated_mb")
    print("  buffer_storage_mb | inference_ms_per_image")


if __name__ == "__main__":
    main()
