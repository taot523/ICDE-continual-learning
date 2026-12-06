from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SleepStats:
    steps: int
    mean_loss: float
    mean_ce_loss: float
    mean_accuracy: float


def _freeze_batchnorm_running_stats(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def _balanced_uniform_probabilities(labels: torch.Tensor) -> torch.Tensor:
    labels = labels.detach().cpu().long()
    classes = torch.unique(labels, sorted=True)
    if int(classes.numel()) == 0:
        raise ValueError("labels cannot be empty.")

    probabilities = torch.zeros(labels.numel(), dtype=torch.float64)
    class_mass = 1.0 / float(classes.numel())
    for class_id in classes.tolist():
        indices = torch.nonzero(labels == int(class_id), as_tuple=False).flatten()
        probabilities[indices] = class_mass / float(indices.numel())
    return probabilities / probabilities.sum()


def class_balanced_sleep_probabilities(buffer) -> torch.Tensor:
    """Equal total replay mass for every class currently stored in memory."""
    _, labels, _ = buffer.get_all(include_uids=False)
    return _balanced_uniform_probabilities(labels)


def sleep_consolidation(
    model,
    buffer,
    device,
    replay_transform,
    sampling_probabilities,
    base_lr: float,
    batch_size: int = 32,
    sleep_passes: float = 2.0,
    sleep_lr_ratio: float = 0.1,
    freeze_bn: bool = True,
    grad_clip_norm: float = 0.0,
) -> SleepStats:
    """Consolidate stored examples using class-balanced cross-entropy replay."""
    if buffer.is_empty() or float(sleep_passes) <= 0.0:
        return SleepStats(0, 0.0, 0.0, 0.0)

    n = len(buffer)
    if sampling_probabilities is None:
        sampling_probabilities = class_balanced_sleep_probabilities(buffer)
    sampling_probabilities = torch.as_tensor(
        sampling_probabilities, dtype=torch.float64, device="cpu"
    )
    if sampling_probabilities.numel() != n:
        raise ValueError("sampling_probabilities must align with the current buffer.")

    steps = max(1, int(math.ceil(float(sleep_passes) * n / int(batch_size))))
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(base_lr) * float(sleep_lr_ratio),
        momentum=0.0,
        weight_decay=0.0,
        nesterov=False,
    )
    model.train()
    if freeze_bn:
        _freeze_batchnorm_running_stats(model)

    total_loss = 0.0
    total_ce = 0.0
    total_correct = 0
    total_count = 0

    for _ in range(steps):
        x_aug, y = buffer.sample(
            batch_size=int(batch_size),
            device=device,
            transform=replay_transform,
            return_logits=False,
            weights=sampling_probabilities,
            replacement=True,
        )

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_aug)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NREM produced non-finite logits before optimizer step")
        ce_loss = F.cross_entropy(logits, y)
        if not torch.isfinite(ce_loss):
            raise FloatingPointError("NREM loss became non-finite")
        loss = ce_loss
        loss.backward()
        if float(grad_clip_norm) > 0.0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                raise FloatingPointError(f"NREM gradient norm became non-finite: {grad_norm}")
        optimizer.step()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and not torch.isfinite(parameter).all():
                raise FloatingPointError(f"NREM optimizer produced non-finite parameter: {name}")

        bsz = int(y.size(0))
        total_loss += float(loss.item()) * bsz
        total_ce += float(ce_loss.item()) * bsz
        total_correct += int((logits.detach().argmax(1) == y).sum().item())
        total_count += bsz

    return SleepStats(
        steps=steps,
        mean_loss=total_loss / max(total_count, 1),
        mean_ce_loss=total_ce / max(total_count, 1),
        mean_accuracy=total_correct / max(total_count, 1),
    )
