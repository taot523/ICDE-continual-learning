from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BFPHParams:
    lr: float = 0.03
    alpha_distill: float = 0.1
    alpha_ce: float = 0.5
    gamma_bfp: float = 1.0
    projection_lr: float = 0.1
    projection_momentum: float = 0.9


def get_bfp_hparams(dataset: str, buffer_size: int) -> BFPHParams:
    """Defaults used for the BFP validation in this project.

    BFP itself introduces gamma=1 and a separate projection optimizer
    (lr=0.1, momentum=0.9). The replay coefficients are inherited from the
    DER++-style baseline. We use the recent IDER reproduction settings:
      CIFAR10/CIFAR100: alpha_distill=0.1, alpha_ce=0.5
      TinyImageNet:     alpha_distill=0.3, alpha_ce=0.8
    The user can override every value from the CLI.
    """
    dataset = str(dataset).lower()
    if dataset == "tinyimagenet":
        return BFPHParams(alpha_distill=0.3, alpha_ce=0.8)
    return BFPHParams(alpha_distill=0.1, alpha_ce=0.5)


class BFPState:
    """Task-level BFP state.

    old_model is the frozen checkpoint produced by the previous completed
    task. projection is re-randomized at the beginning of every task t>1.
    """

    def __init__(self, feature_dim: int = 512):
        self.feature_dim = int(feature_dim)
        self.old_model: Optional[nn.Module] = None
        self.projection: Optional[nn.Linear] = None
        self.projection_optimizer: Optional[torch.optim.Optimizer] = None

    def prepare_task(self, device, projection_lr: float, projection_momentum: float) -> None:
        if self.old_model is None:
            self.projection = None
            self.projection_optimizer = None
            return
        # Paper: A is a linear backward projection, randomly initialized and
        # re-optimized at every new task.
        self.projection = nn.Linear(self.feature_dim, self.feature_dim, bias=False).to(device)
        self.projection_optimizer = torch.optim.SGD(
            self.projection.parameters(),
            lr=float(projection_lr),
            momentum=float(projection_momentum),
            weight_decay=0.0,
        )

    def commit_task(self, model) -> None:
        # Sleep is considered part of the completed task. Therefore, when BFP
        # is combined with REM, the next task protects the consolidated state.
        self.old_model = copy.deepcopy(model).eval()
        for p in self.old_model.parameters():
            p.requires_grad_(False)
        self.projection = None
        self.projection_optimizer = None


def _penultimate(model, x):
    _, feats = model(x, return_features=True)
    return feats["penultimate"]


def train_bfp_epoch(
    *,
    model,
    loader,
    buffer,
    optimizer,
    device,
    replay_batch_size: int,
    replay_transform,
    state: BFPState,
    alpha_distill: float,
    alpha_ce: float,
    gamma_bfp: float,
    update_buffer: bool = False,
):
    """Train one BFP epoch.

    For task t>1 the objective mirrors Eqs. 8--12 of the BFP paper:

        L = L_current_CE
            + alpha_ce * L_replay_CE
            + alpha_distill * L_replay_logit
            + gamma_bfp * L_BFP

    where L_BFP is evaluated on *both* the current online mini-batch and an
    independently sampled replay mini-batch.  Replay CE, replay-logit, and the
    replay part of BFP use independent memory samples, matching the paper's
    supplementary algorithm.

    The project uses a mean-squared feature error as a normalized squared-L2
    implementation of the projection objective; this keeps its scale stable
    across 512-D CIFAR/TinyImageNet penultimate features while preserving the
    same optimum A h_t(x) = h_{t-1}(x).
    """
    model.train()
    if state.old_model is not None:
        state.old_model.eval()
        if state.projection is None or state.projection_optimizer is None:
            raise RuntimeError("BFP projection was not prepared for this task.")
        state.projection.train()

    totals = {
        "loss": 0.0,
        "current_ce": 0.0,
        "replay_ce": 0.0,
        "logit": 0.0,
        "bfp": 0.0,
        "bfp_current": 0.0,
        "bfp_replay": 0.0,
        "count": 0,
        "correct": 0,
    }

    for batch in loader:
        if len(batch) < 3:
            raise RuntimeError("BFP training requires (augmented_x, y, not_aug_x).")
        x_cpu, y_cpu, not_aug_cpu = batch[0], batch[1], batch[2]
        x = x_cpu.to(device)
        y = y_cpu.to(device)

        optimizer.zero_grad(set_to_none=True)
        if state.projection_optimizer is not None:
            state.projection_optimizer.zero_grad(set_to_none=True)

        current_logits = model(x)
        current_ce = F.cross_entropy(current_logits, y)
        replay_ce = torch.zeros((), device=device)
        logit_loss = torch.zeros((), device=device)
        bfp_current = torch.zeros((), device=device)
        bfp_replay = torch.zeros((), device=device)
        bfp_loss = torch.zeros((), device=device)
        loss = current_ce

        # Task 1 has no previous-task feature space to project back to.
        if state.old_model is not None:
            # Eq. 11 includes the current online stream D_t.
            current_feat = _penultimate(model, x)
            with torch.no_grad():
                old_current_feat = _penultimate(state.old_model, x)
            bfp_current = F.mse_loss(
                state.projection(current_feat), old_current_feat
            )

            if not buffer.is_empty():
                # Eq. 9: replay cross entropy.
                replay_x_ce, replay_y_ce = buffer.sample(
                    replay_batch_size,
                    device,
                    transform=replay_transform,
                )
                replay_ce = F.cross_entropy(model(replay_x_ce), replay_y_ce)
                loss = loss + float(alpha_ce) * replay_ce

                # Eq. 10: previous-task output distillation.  The BFP paper
                # keeps f^{t-1}; therefore the target is recomputed by the
                # frozen previous-task model instead of trajectory logits.
                replay_x_logit, _ = buffer.sample(
                    replay_batch_size,
                    device,
                    transform=replay_transform,
                )
                with torch.no_grad():
                    old_logits = state.old_model(replay_x_logit)
                new_logits = model(replay_x_logit)
                logit_loss = F.mse_loss(new_logits, old_logits)
                loss = loss + float(alpha_distill) * logit_loss

                # Eq. 11 also includes independently sampled replay examples M.
                replay_x_bfp, _ = buffer.sample(
                    replay_batch_size,
                    device,
                    transform=replay_transform,
                )
                new_feat = _penultimate(model, replay_x_bfp)
                with torch.no_grad():
                    old_feat = _penultimate(state.old_model, replay_x_bfp)
                bfp_replay = F.mse_loss(
                    state.projection(new_feat), old_feat
                )

            # Online + replay BFP.  Averaging the two components avoids making
            # gamma depend on whether replay is currently available.
            if not buffer.is_empty():
                bfp_loss = 0.5 * (bfp_current + bfp_replay)
            else:
                bfp_loss = bfp_current
            loss = loss + float(gamma_bfp) * bfp_loss

        loss.backward()
        optimizer.step()
        if state.projection_optimizer is not None:
            state.projection_optimizer.step()

        # Preserve the project's one-pass stream semantics: raw, non-augmented
        # examples enter memory only during epoch 0.
        if update_buffer:
            buffer.add_data(examples=not_aug_cpu, labels=y_cpu)

        bs = int(y.size(0))
        totals["loss"] += float(loss.item()) * bs
        totals["current_ce"] += float(current_ce.item()) * bs
        totals["replay_ce"] += float(replay_ce.item()) * bs
        totals["logit"] += float(logit_loss.item()) * bs
        totals["bfp"] += float(bfp_loss.item()) * bs
        totals["bfp_current"] += float(bfp_current.item()) * bs
        totals["bfp_replay"] += float(bfp_replay.item()) * bs
        totals["correct"] += int((current_logits.detach().argmax(1) == y).sum().item())
        totals["count"] += bs

    n = max(int(totals["count"]), 1)
    return {
        "loss": totals["loss"] / n,
        "train_accuracy": totals["correct"] / n,
        "components": {
            "current_ce": totals["current_ce"] / n,
            "replay_ce": totals["replay_ce"] / n,
            "logit": totals["logit"] / n,
            "bfp": totals["bfp"] / n,
            "bfp_current": totals["bfp_current"] / n,
            "bfp_replay": totals["bfp_replay"] / n,
        },
    }
