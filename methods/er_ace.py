from __future__ import annotations

from dataclasses import dataclass, field
from typing import Set

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineLinear(nn.Module):
    """Cosine classifier used by the public ER-ACE implementation.

    The original/public implementation normalizes both features and classifier
    weights and multiplies cosine similarity by a fixed scale (default 10).
    """

    def __init__(self, in_features: int, out_features: int, scale: float = 10.0):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.scale = float(scale)
        self.linear = nn.Linear(self.in_features, self.out_features, bias=False)

    @property
    def weight(self):
        return self.linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, p=2, dim=1, eps=1e-5)
        w = F.normalize(self.linear.weight, p=2, dim=1, eps=1e-5)
        return self.scale * torch.matmul(x, w.t())


@dataclass
class ERACEState:
    """Persistent stream state needed by ER-ACE's asymmetric mask."""

    seen_so_far: Set[int] = field(default_factory=set)


def _masked_stream_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    state: ERACEState,
    task_id: int,
) -> torch.Tensor:
    """Apply the ER-ACE asymmetric mask to incoming-stream logits.

    This follows the public Mammoth ER-ACE implementation for the fixed,
    contiguous class order used by this project:
      * update the set of classes observed so far;
      * from task 2 onward, keep logits for classes present in this incoming
        minibatch and for not-yet-seen/future class indices;
      * mask previously seen classes that are absent from the incoming batch.

    Replay examples are *not* masked and always use full-class cross entropy.
    """

    present = torch.unique(labels.detach()).long()
    state.seen_so_far.update(int(c) for c in present.cpu().tolist())

    # Public ER-ACE does not mask the first task.
    if int(task_id) <= 0:
        return logits

    if not state.seen_so_far:
        return logits

    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[:, present] = True

    # The official implementation uses seen_so_far.max(): onward.  The task
    # splits in this project are contiguous (0..9 / 0..99), so this is exact.
    max_seen = max(state.seen_so_far)
    mask[:, max_seen:] = True

    return logits.masked_fill(~mask, -1e9)


def train_er_ace_epoch(
    model,
    loader,
    buffer,
    optimizer,
    device,
    replay_batch_size,
    replay_transform,
    state: ERACEState,
    task_id: int,
    update_buffer: bool = False,
):
    """Train one ER-ACE epoch with one-pass reservoir insertion.

    Current-stream samples use asymmetric CE; replayed memory samples use
    ordinary full-class CE.  Loss weights are 1 and 1, matching ER-ACE.
    """

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    current_loss_sum = 0.0
    replay_loss_sum = 0.0
    replay_count = 0

    for batch in loader:
        if len(batch) < 3:
            raise RuntimeError("ER-ACE training requires (augmented_x, y, not_aug_x).")

        x_cpu, y_cpu, not_aug_cpu = batch[0], batch[1], batch[2]
        x = x_cpu.to(device)
        y = y_cpu.to(device)

        optimizer.zero_grad(set_to_none=True)

        current_logits_full = model(x)
        current_logits_loss = _masked_stream_logits(
            logits=current_logits_full,
            labels=y,
            state=state,
            task_id=task_id,
        )
        current_loss = F.cross_entropy(current_logits_loss, y)
        loss = current_loss

        replay_loss = None
        # Match the public task-aware ER-ACE behavior: replay starts from task 2.
        if int(task_id) > 0 and not buffer.is_empty():
            replay_x, replay_y = buffer.sample(
                replay_batch_size,
                device,
                transform=replay_transform,
                return_logits=False,
            )
            replay_logits = model(replay_x)
            replay_loss = F.cross_entropy(replay_logits, replay_y)
            loss = loss + replay_loss

        loss.backward()
        optimizer.step()

        if update_buffer:
            buffer.add_data(
                examples=not_aug_cpu,
                labels=y_cpu,
                logits=None,
            )

        batch_n = int(y.size(0))
        total_loss += float(loss.item()) * batch_n
        current_loss_sum += float(current_loss.item()) * batch_n
        if replay_loss is not None:
            replay_loss_sum += float(replay_loss.item()) * batch_n
            replay_count += batch_n
        total_correct += int((current_logits_full.detach().argmax(1) == y).sum().item())
        total_count += batch_n

    stats = {
        "loss": total_loss / max(total_count, 1),
        "current_ce": current_loss_sum / max(total_count, 1),
        "replay_ce": replay_loss_sum / max(replay_count, 1) if replay_count else 0.0,
        "train_accuracy": total_correct / max(total_count, 1),
    }
    return stats
