"""SARL (ICLR 2025) adaptation for the SI-SRC continual-learning harness.

The implementation follows the public SARL algorithmic structure:
  * sparse k-WTA ResNet (constructed in ``models.sparse_resnet``),
  * replay CE + stored-logit consistency,
  * class-prototype stability on replayed old classes,
  * old-model consistency on the current stream after warm-up,
  * semantic relation loss between new-class prototypes and semantically
    similar/dissimilar learned-class prototypes.

Reservoir insertion follows the selected dataset protocol: one-pass on CIFAR
and repeated insertion on TinyImageNet.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class SARLHyperParams:
    alpha: float
    beta: float
    op_weight: float
    sim_thresh: float
    sm_weight: float
    kw: Tuple[float, float, float, float]
    warmup_epochs: int
    paper_epochs: int
    paper_lr_steps: Tuple[int, ...]
    lr: float = 0.03


def get_sarl_hparams(dataset: str, buffer_size: int) -> SARLHyperParams:
    """Public SARL hyper-parameters, with nearest published buffer regime.

    The official scripts publish CIFAR10/CIFAR100/TinyImageNet settings for
    buffers 200 and 500. This project uses larger memories for CIFAR100/Tiny;
    for >=500 we use the published 500-buffer parameter regime rather than
    tuning on our validation results.
    """
    dataset = str(dataset).lower()
    large = int(buffer_size) >= 500
    if dataset == "cifar10":
        return SARLHyperParams(
            alpha=0.2,
            beta=1.0,
            op_weight=0.5,
            sim_thresh=0.8,
            sm_weight=0.01,
            kw=(0.8, 0.8, 0.8, 0.8),
            warmup_epochs=3,
            paper_epochs=20,
            paper_lr_steps=(15,),
        )
    if dataset == "cifar100":
        # Official: alpha=0.5 for M=200, alpha=0.2 for M=500.
        return SARLHyperParams(
            alpha=0.2 if large else 0.5,
            beta=1.0,
            op_weight=0.5,
            sim_thresh=0.8,
            sm_weight=0.01,
            kw=(0.9, 0.9, 0.9, 0.9),
            warmup_epochs=3,
            paper_epochs=50,
            paper_lr_steps=(35, 45),
        )
    if dataset == "tinyimagenet":
        # Official: alpha/op_weight=(0.2,0.2) for M=200 and (0.5,0.5) for M=500.
        return SARLHyperParams(
            alpha=0.5 if large else 0.2,
            beta=1.0,
            op_weight=0.5 if large else 0.2,
            sim_thresh=0.8,
            sm_weight=0.01,
            kw=(0.9, 0.9, 0.9, 0.9),
            warmup_epochs=3,
            paper_epochs=100,
            paper_lr_steps=(70, 90),
        )
    raise ValueError(f"Unsupported SARL dataset: {dataset}")


def scaled_lr_milestones(hp: SARLHyperParams, epochs_per_task: int) -> List[int]:
    """Scale the public SARL milestone fractions to the chosen task budget."""
    epochs_per_task = int(epochs_per_task)
    if epochs_per_task <= 0:
        return []
    out = []
    for step in hp.paper_lr_steps:
        ratio = float(step) / float(hp.paper_epochs)
        scaled = int(round(ratio * epochs_per_task))
        scaled = min(max(scaled, 1), max(epochs_per_task - 1, 1))
        if scaled not in out:
            out.append(scaled)
    return sorted(out)


@dataclass
class SARLState:
    num_classes: int
    feature_dim: int = 512
    prototypes: torch.Tensor = field(init=False)
    learned_classes: Set[int] = field(default_factory=set)
    positive_groups: Dict[int, Set[int]] = field(default_factory=dict)
    old_model: Optional[nn.Module] = None
    semantic_groups_ready: bool = False

    def __post_init__(self):
        self.prototypes = torch.zeros(self.num_classes, self.feature_dim, dtype=torch.float32)

    def to_device_prototype(self, class_id: int, device) -> torch.Tensor:
        return self.prototypes[int(class_id)].to(device)


def _forward_features(model, x):
    logits, feats = model(x, return_features=True)
    feature = feats.get("penultimate", feats.get("feat"))
    if feature is None:
        raise RuntimeError("SARL requires a penultimate/feat representation from the model.")
    return logits, feature


@torch.no_grad()
def estimate_class_prototypes(model, loader, device) -> Dict[int, torch.Tensor]:
    """Estimate normalized class prototypes from a deterministic/current-task loader."""
    was_training = model.training
    model.eval()
    sums: Dict[int, torch.Tensor] = {}
    counts: Dict[int, int] = {}
    for batch in loader:
        x = batch[0].to(device)
        y = batch[1].to(device).long()
        _, feat = _forward_features(model, x)
        feat = F.normalize(feat, dim=1)
        for cls in torch.unique(y).tolist():
            cls = int(cls)
            mask = y == cls
            vec = feat[mask].sum(dim=0).detach().cpu()
            sums[cls] = sums.get(cls, torch.zeros_like(vec)) + vec
            counts[cls] = counts.get(cls, 0) + int(mask.sum().item())
    if was_training:
        model.train()
    result = {}
    for cls, total in sums.items():
        proto = total / max(counts[cls], 1)
        result[cls] = F.normalize(proto.unsqueeze(0), dim=1).squeeze(0)
    return result


@torch.no_grad()
def prepare_semantic_groups(
    *,
    model,
    state: SARLState,
    current_loader,
    current_classes: Sequence[int],
    device,
    sim_thresh: float,
) -> Dict[int, List[int]]:
    """Compute SARL's semantic positive groups for the current task classes."""
    current = estimate_class_prototypes(model, current_loader, device)
    all_classes = sorted(state.learned_classes.union(int(c) for c in current_classes))
    groups: Dict[int, List[int]] = {}
    for cls in current_classes:
        cls = int(cls)
        if cls not in current:
            state.positive_groups[cls] = set()
            groups[cls] = []
            continue
        ref = current[cls].to(device)
        positives: Set[int] = set()
        for other in all_classes:
            if other == cls:
                continue
            if other in current:
                candidate = current[other].to(device)
            elif other in state.learned_classes:
                candidate = state.to_device_prototype(other, device)
            else:
                continue
            sim = F.cosine_similarity(ref.unsqueeze(0), candidate.unsqueeze(0), dim=1).item()
            if sim > float(sim_thresh):
                positives.add(int(other))
        state.positive_groups[cls] = positives
        groups[cls] = sorted(positives)
    state.semantic_groups_ready = True
    return groups


def _semantic_relation_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    state: SARLState,
    current_classes: Sequence[int],
) -> torch.Tensor:
    """SARL semantic loss: similar prototype distance / dissimilar distance."""
    device = features.device
    feats = F.normalize(features, dim=1)
    batch_prototypes: Dict[int, torch.Tensor] = {}
    for cls in torch.unique(labels).tolist():
        cls = int(cls)
        mask = labels == cls
        batch_prototypes[cls] = feats[mask].mean(dim=0)

    current_set = {int(c) for c in current_classes}
    new_labels = [c for c in batch_prototypes if c in current_set and c not in state.learned_classes]
    all_labels = sorted(state.learned_classes.union(new_labels))
    total = torch.zeros((), device=device)
    valid_terms = 0

    for cls in new_labels:
        anchor = batch_prototypes[cls]
        positives = state.positive_groups.get(cls, set())
        pos_dist = torch.zeros((), device=device)
        neg_dist = torch.zeros((), device=device)
        pos_count = 0
        neg_count = 0
        for other in all_labels:
            if other == cls:
                continue
            if other in batch_prototypes:
                target = batch_prototypes[other]
            elif other in state.learned_classes:
                target = state.to_device_prototype(other, device)
            else:
                continue
            d = F.mse_loss(anchor, target)
            if other in positives:
                pos_dist = pos_dist + d
                pos_count += 1
            else:
                neg_dist = neg_dist + d
                neg_count += 1
        if neg_count > 0 and float(neg_dist.detach().item()) > 1e-12:
            # Same ratio form as the public implementation. If no semantic
            # positive exists, the numerator is zero and no attraction is added.
            total = total + pos_dist / neg_dist
            valid_terms += 1
    return total if valid_terms > 0 else torch.zeros((), device=device)


def train_sarl_epoch(
    *,
    model,
    loader,
    buffer,
    optimizer,
    device,
    replay_batch_size: int,
    replay_transform,
    state: SARLState,
    current_classes: Sequence[int],
    task_id: int,
    epoch_idx: int,
    hp: SARLHyperParams,
    update_buffer: bool = False,
):
    model.train()
    if state.old_model is not None:
        state.old_model.eval()

    total_loss = total_correct = total_count = 0
    components = {"ce": 0.0, "replay_ce": 0.0, "logit": 0.0, "old_consistency": 0.0, "prototype": 0.0, "semantic": 0.0}

    for batch in loader:
        if len(batch) < 3:
            raise RuntimeError("SARL training requires (augmented_x, y, not_aug_x).")
        x_cpu, y_cpu, not_aug_cpu = batch[0], batch[1], batch[2]
        x = x_cpu.to(device)
        y = y_cpu.to(device).long()
        optimizer.zero_grad(set_to_none=True)

        loss = torch.zeros((), device=device)

        # Replay branch: DER-like historical logits + hard-label CE, followed by
        # object-prototype stability on learned classes.
        if not buffer.is_empty():
            replay_x, replay_y, old_logits = buffer.sample(
                replay_batch_size,
                device,
                transform=replay_transform,
                return_logits=True,
            )
            replay_out, replay_feat = _forward_features(model, replay_x)
            replay_ce = F.cross_entropy(replay_out, replay_y)
            loss = loss + replay_ce
            components["replay_ce"] += float(replay_ce.detach().item())
            if old_logits is not None:
                reg = float(hp.alpha) * F.mse_loss(replay_out, old_logits)
                loss = loss + reg
                components["logit"] += float(reg.detach().item())

            if int(task_id) > 0 and state.learned_classes:
                replay_feat = F.normalize(replay_feat, dim=1)
                proto_reg = torch.zeros((), device=device)
                proto_terms = 0
                for cls in torch.unique(replay_y).tolist():
                    cls = int(cls)
                    if cls not in state.learned_classes:
                        continue
                    mask = replay_y == cls
                    mean_feat = replay_feat[mask].mean(dim=0)
                    proto_reg = proto_reg + F.mse_loss(mean_feat, state.to_device_prototype(cls, device))
                    proto_terms += 1
                if proto_terms > 0:
                    proto_reg = float(hp.op_weight) * proto_reg
                    loss = loss + proto_reg
                    components["prototype"] += float(proto_reg.detach().item())

        current_out, current_feat = _forward_features(model, x)
        trajectory_logits = current_out.detach()
        ce = F.cross_entropy(current_out, y)
        loss = loss + ce
        components["ce"] += float(ce.detach().item())

        if (
            int(task_id) > 0
            and int(epoch_idx) > int(hp.warmup_epochs)
            and state.old_model is not None
        ):
            with torch.no_grad():
                old_out = state.old_model(x)
            old_cons = float(hp.beta) * F.mse_loss(current_out, old_out)
            loss = loss + old_cons
            components["old_consistency"] += float(old_cons.detach().item())

            if state.semantic_groups_ready:
                semantic = _semantic_relation_loss(current_feat, y, state, current_classes)
                semantic = float(hp.sm_weight) * semantic
                loss = loss + semantic
                components["semantic"] += float(semantic.detach().item())

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite SARL loss: {loss.detach().item()}")
        loss.backward()
        optimizer.step()

        if update_buffer:
            buffer.add_data(examples=not_aug_cpu, labels=y_cpu, logits=trajectory_logits.cpu())

        bs = int(y.size(0))
        total_loss += float(loss.detach().item()) * bs
        total_correct += int((current_out.detach().argmax(1) == y).sum().item())
        total_count += bs

    denom_batches = max(len(loader), 1)
    components = {k: v / denom_batches for k, v in components.items()}
    return {
        "loss": total_loss / max(total_count, 1),
        "train_accuracy": total_correct / max(total_count, 1),
        "components": components,
    }


@torch.no_grad()
def finalize_sarl_task(
    *,
    model,
    state: SARLState,
    current_loader,
    current_classes: Sequence[int],
    device,
):
    """Commit final current-task prototypes and the consolidated old model."""
    current = estimate_class_prototypes(model, current_loader, device)
    for cls in current_classes:
        cls = int(cls)
        if cls in current:
            state.prototypes[cls].copy_(current[cls].detach().cpu())
            state.learned_classes.add(cls)
    state.old_model = deepcopy(model).to(device)
    state.old_model.eval()
    for p in state.old_model.parameters():
        p.requires_grad_(False)
    state.semantic_groups_ready = False
    return {int(c): state.prototypes[int(c)].clone() for c in current_classes if int(c) in state.learned_classes}
