from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class BufferFeatureSnapshot:
    uids: torch.Tensor
    labels: torch.Tensor
    features: torch.Tensor


@dataclass
class TestFeatureSnapshot:
    task_id: int
    labels: torch.Tensor
    features: torch.Tensor


def _transform_batch(examples: torch.Tensor, transform) -> torch.Tensor:
    if transform is None:
        return examples.clone()
    return torch.stack([transform(x) for x in examples], dim=0)


def _class_to_task(tasks, last_task_exclusive: int) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    for task_id, task in enumerate(tasks[: int(last_task_exclusive)]):
        for class_id in task["classes"]:
            mapping[int(class_id)] = int(task_id)
    return mapping


@torch.no_grad()
def _extract_buffer_features(model, buffer, device, eval_transform, batch_size: int = 128):
    raw, labels, _, uids = buffer.get_all(include_uids=True)
    features = []
    was_training = model.training
    model.eval()
    for start in range(0, len(buffer), int(batch_size)):
        end = min(start + int(batch_size), len(buffer))
        x = _transform_batch(raw[start:end], eval_transform).to(device)
        _, feature_dict = model(x, return_features=True)
        features.append(feature_dict["penultimate"].detach().cpu())
    if was_training:
        model.train()
    return torch.cat(features, dim=0), labels.long().cpu(), uids.long().cpu()


@torch.no_grad()
def capture_buffer_feature_snapshot(
    model,
    buffer,
    device,
    eval_transform,
    old_classes: Sequence[int],
    batch_size: int = 128,
) -> Optional[BufferFeatureSnapshot]:
    if buffer.is_empty() or len(old_classes) == 0:
        return None
    features, labels, uids = _extract_buffer_features(
        model=model,
        buffer=buffer,
        device=device,
        eval_transform=eval_transform,
        batch_size=batch_size,
    )
    old_mask = torch.zeros(labels.numel(), dtype=torch.bool)
    for class_id in old_classes:
        old_mask |= labels == int(class_id)
    if int(old_mask.sum()) == 0:
        return None
    return BufferFeatureSnapshot(
        uids=uids[old_mask].clone(),
        labels=labels[old_mask].clone(),
        features=features[old_mask].clone(),
    )


@torch.no_grad()
def _extract_loader_features(model, loader, device):
    features = []
    labels = []
    was_training = model.training
    model.eval()
    for batch in loader:
        x = batch[0].to(device)
        y = batch[1].long().cpu()
        _, feature_dict = model(x, return_features=True)
        features.append(feature_dict["penultimate"].detach().cpu())
        labels.append(y)
    if was_training:
        model.train()
    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def capture_test_feature_snapshots(
    model,
    tasks,
    old_task_count: int,
    device,
) -> Dict[int, TestFeatureSnapshot]:
    snapshots: Dict[int, TestFeatureSnapshot] = {}
    for task_id in range(int(old_task_count)):
        features, labels = _extract_loader_features(
            model=model,
            loader=tasks[task_id]["test_loader"],
            device=device,
        )
        snapshots[int(task_id)] = TestFeatureSnapshot(
            task_id=int(task_id),
            labels=labels.clone(),
            features=features.clone(),
        )
    return snapshots


def _cosine_drift(reference_features: torch.Tensor, current_features: torch.Tensor) -> torch.Tensor:
    if reference_features.shape != current_features.shape:
        raise ValueError(
            f"Feature shapes must match, got {tuple(reference_features.shape)} and "
            f"{tuple(current_features.shape)}."
        )
    ref = F.normalize(reference_features.float(), dim=1)
    cur = F.normalize(current_features.float(), dim=1)
    return 1.0 - (ref * cur).sum(dim=1).clamp(-1.0, 1.0)


@torch.no_grad()
def evaluate_buffer_feature_drift(
    model,
    buffer,
    device,
    eval_transform,
    reference: Optional[BufferFeatureSnapshot],
    tasks,
    old_task_count: int,
    batch_size: int = 128,
):
    if reference is None or buffer.is_empty():
        return {
            "overall_mean": float("nan"),
            "overall_median": float("nan"),
            "survival_fraction": 0.0,
            "n_reference": 0,
            "n_surviving": 0,
            "per_task": {},
        }

    current_features, current_labels, current_uids = _extract_buffer_features(
        model=model,
        buffer=buffer,
        device=device,
        eval_transform=eval_transform,
        batch_size=batch_size,
    )
    current_lookup = {int(uid): idx for idx, uid in enumerate(current_uids.tolist())}
    ref_indices: List[int] = []
    cur_indices: List[int] = []
    for ref_idx, uid in enumerate(reference.uids.tolist()):
        cur_idx = current_lookup.get(int(uid))
        if cur_idx is not None:
            ref_indices.append(int(ref_idx))
            cur_indices.append(int(cur_idx))

    if not ref_indices:
        return {
            "overall_mean": float("nan"),
            "overall_median": float("nan"),
            "survival_fraction": 0.0,
            "n_reference": int(reference.uids.numel()),
            "n_surviving": 0,
            "per_task": {},
        }

    ref_features = reference.features[torch.tensor(ref_indices, dtype=torch.long)]
    ref_labels = reference.labels[torch.tensor(ref_indices, dtype=torch.long)]
    cur_features = current_features[torch.tensor(cur_indices, dtype=torch.long)]
    drift = _cosine_drift(ref_features, cur_features)

    class_to_task = _class_to_task(tasks, old_task_count)
    per_task: Dict[str, float] = {}
    for task_id in range(int(old_task_count)):
        task_mask = torch.tensor(
            [class_to_task.get(int(y), -1) == task_id for y in ref_labels.tolist()],
            dtype=torch.bool,
        )
        if int(task_mask.sum()) > 0:
            per_task[f"task{task_id + 1}"] = float(drift[task_mask].mean().item())

    return {
        "overall_mean": float(drift.mean().item()),
        "overall_median": float(drift.median().item()),
        "survival_fraction": float(len(ref_indices) / max(int(reference.uids.numel()), 1)),
        "n_reference": int(reference.uids.numel()),
        "n_surviving": int(len(ref_indices)),
        "per_task": per_task,
    }


@torch.no_grad()
def evaluate_test_feature_drift(
    model,
    tasks,
    device,
    references: Mapping[int, TestFeatureSnapshot],
):
    per_task: Dict[str, float] = {}
    all_drifts = []
    for task_id, reference in references.items():
        current_features, current_labels = _extract_loader_features(
            model=model,
            loader=tasks[int(task_id)]["test_loader"],
            device=device,
        )
        if current_labels.shape != reference.labels.shape or not torch.equal(
            current_labels, reference.labels
        ):
            raise RuntimeError(
                "Test loader order/labels changed between diagnostic snapshots. "
                "Use shuffle=False for test loaders."
            )
        drift = _cosine_drift(reference.features, current_features)
        per_task[f"task{int(task_id) + 1}"] = float(drift.mean().item())
        all_drifts.append(drift)

    if not all_drifts:
        return {
            "overall_mean": float("nan"),
            "overall_median": float("nan"),
            "per_task": {},
        }
    all_drifts = torch.cat(all_drifts, dim=0)
    return {
        "overall_mean": float(all_drifts.mean().item()),
        "overall_median": float(all_drifts.median().item()),
        "per_task": per_task,
    }


@torch.no_grad()
def evaluate_buffer_accuracy_by_task(
    model,
    buffer,
    device,
    eval_transform,
    tasks,
    seen_task_count: int,
    batch_size: int = 128,
):
    if buffer.is_empty():
        return {f"task{i + 1}": float("nan") for i in range(int(seen_task_count))}

    raw, labels, _ = buffer.get_all(include_uids=False)
    pred_chunks = []
    was_training = model.training
    model.eval()
    for start in range(0, len(buffer), int(batch_size)):
        end = min(start + int(batch_size), len(buffer))
        x = _transform_batch(raw[start:end], eval_transform).to(device)
        logits = model(x)
        pred_chunks.append(logits.argmax(dim=1).cpu())
    if was_training:
        model.train()
    preds = torch.cat(pred_chunks, dim=0)

    class_to_task = _class_to_task(tasks, seen_task_count)
    out: Dict[str, float] = {}
    for task_id in range(int(seen_task_count)):
        mask = torch.tensor(
            [class_to_task.get(int(y), -1) == task_id for y in labels.tolist()],
            dtype=torch.bool,
        )
        if int(mask.sum()) == 0:
            out[f"task{task_id + 1}"] = float("nan")
        else:
            out[f"task{task_id + 1}"] = float((preds[mask] == labels[mask]).float().mean().item())
    return out


@torch.no_grad()
def _buffer_class_prototypes(
    model,
    buffer,
    device,
    eval_transform,
    seen_classes: Sequence[int],
    batch_size: int = 128,
):
    if buffer.is_empty():
        return torch.empty((0,), dtype=torch.long), torch.empty((0, 0))
    features, labels, _ = _extract_buffer_features(
        model=model,
        buffer=buffer,
        device=device,
        eval_transform=eval_transform,
        batch_size=batch_size,
    )
    prototypes = []
    class_ids = []
    for class_id in [int(c) for c in seen_classes]:
        mask = labels == int(class_id)
        if int(mask.sum()) == 0:
            continue
        proto = F.normalize(features[mask].mean(dim=0, keepdim=True).float(), dim=1).squeeze(0)
        prototypes.append(proto)
        class_ids.append(int(class_id))
    if not prototypes:
        return torch.empty((0,), dtype=torch.long), torch.empty((0, features.size(1)))
    return torch.tensor(class_ids, dtype=torch.long), torch.stack(prototypes, dim=0)


@torch.no_grad()
def evaluate_ncm_by_task(
    model,
    buffer,
    tasks,
    seen_task_count: int,
    device,
    eval_transform,
    batch_size: int = 128,
):
    seen_classes = [
        int(c)
        for task in tasks[: int(seen_task_count)]
        for c in task["classes"]
    ]
    class_ids, prototypes = _buffer_class_prototypes(
        model=model,
        buffer=buffer,
        device=device,
        eval_transform=eval_transform,
        seen_classes=seen_classes,
        batch_size=batch_size,
    )
    if class_ids.numel() == 0:
        return {
            "per_task": {f"task{i + 1}": float("nan") for i in range(int(seen_task_count))},
            "mean": float("nan"),
            "num_prototype_classes": 0,
        }

    prototypes = prototypes.to(device)
    class_ids_device = class_ids.to(device)
    per_task: Dict[str, float] = {}
    all_correct = 0
    all_count = 0
    was_training = model.training
    model.eval()
    for task_id in range(int(seen_task_count)):
        correct = 0
        count = 0
        for batch in tasks[task_id]["test_loader"]:
            x = batch[0].to(device)
            y = batch[1].to(device)
            _, feature_dict = model(x, return_features=True)
            features = F.normalize(feature_dict["penultimate"], dim=1)
            similarity = features @ prototypes.t()
            pred = class_ids_device[similarity.argmax(dim=1)]
            correct += int((pred == y).sum().item())
            count += int(y.numel())
        per_task[f"task{task_id + 1}"] = correct / max(count, 1)
        all_correct += correct
        all_count += count
    if was_training:
        model.train()

    return {
        "per_task": per_task,
        "mean": all_correct / max(all_count, 1),
        "num_prototype_classes": int(class_ids.numel()),
    }


def build_diagnostic_rows(
    current_task_id: int,
    stage: str,
    fc_test_by_task: Mapping[str, float],
    buffer_acc_by_task: Mapping[str, float],
    ncm_by_task: Mapping[str, float],
    buffer_drift_by_task: Mapping[str, float],
    test_drift_by_task: Mapping[str, float],
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    keys = sorted(
        set(fc_test_by_task)
        | set(buffer_acc_by_task)
        | set(ncm_by_task)
        | set(buffer_drift_by_task)
        | set(test_drift_by_task),
        key=lambda x: int(x.replace("task", "")),
    )
    for key in keys:
        fc = float(fc_test_by_task.get(key, float("nan")))
        buf = float(buffer_acc_by_task.get(key, float("nan")))
        ncm = float(ncm_by_task.get(key, float("nan")))
        bdrift = float(buffer_drift_by_task.get(key, float("nan")))
        tdrift = float(test_drift_by_task.get(key, float("nan")))
        rows.append(
            {
                "after_task": int(current_task_id) + 1,
                "stage": str(stage),
                "evaluated_task": int(key.replace("task", "")),
                "fc_test_accuracy": fc,
                "buffer_accuracy": buf,
                "buffer_test_gap": buf - fc,
                "ncm_test_accuracy": ncm,
                "ncm_minus_fc": ncm - fc,
                "buffer_feature_drift": bdrift,
                "test_feature_drift": tdrift,
                "test_minus_buffer_drift": tdrift - bdrift,
            }
        )
    return rows
