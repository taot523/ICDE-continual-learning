import csv
import json
from pathlib import Path

import numpy as np
import torch


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(value):
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if hasattr(value, "item"):
            return value.item()
        return str(value)

    with path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, ensure_ascii=False, default=default)


def save_accuracy_matrix(matrix, path):
    matrix = np.asarray(matrix, dtype=np.float64)
    num_tasks = matrix.shape[0]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["after_task"] + [f"task{i + 1}" for i in range(num_tasks)])
        for row in range(num_tasks):
            values = []
            for col in range(num_tasks):
                value = matrix[row, col]
                values.append("" if np.isnan(value) else f"{value:.6f}")
            writer.writerow([row + 1] + values)


def save_diagnostic_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "after_task",
        "stage",
        "evaluated_task",
        "fc_test_accuracy",
        "buffer_accuracy",
        "buffer_test_gap",
        "ncm_test_accuracy",
        "ncm_minus_fc",
        "buffer_feature_drift",
        "test_feature_drift",
        "test_minus_buffer_drift",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_key_value_csv(mapping, path):
    """Save a flat metrics mapping as a one-row CSV.

    Nested dict/list values are JSON-serialized so the file remains readable by
    pandas without silently dropping structured profiling metadata.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {}
    for key, value in mapping.items():
        if isinstance(value, (dict, list, tuple)):
            flat[str(key)] = json.dumps(value, ensure_ascii=False, default=str)
        elif isinstance(value, torch.Tensor):
            flat[str(key)] = json.dumps(value.detach().cpu().tolist(), ensure_ascii=False)
        elif isinstance(value, np.ndarray):
            flat[str(key)] = json.dumps(value.tolist(), ensure_ascii=False)
        else:
            flat[str(key)] = value
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(flat.keys()))
        writer.writeheader()
        writer.writerow(flat)
