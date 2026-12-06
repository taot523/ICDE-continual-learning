from __future__ import annotations

import random
from typing import Optional, Tuple

import torch


class ReservoirBuffer:
    """CPU replay buffer with true one-pass reservoir sampling.

    Raw examples are stored in [0, 1] before normalization. Each stream example
    receives a monotonically increasing UID. The UID survives slot movement and
    allows feature snapshots to be matched across tasks even when reservoir
    replacement changes buffer positions.
    """

    def __init__(self, buffer_size: int, seed: int = 0):
        self.buffer_size = int(buffer_size)
        if self.buffer_size <= 0:
            raise ValueError("buffer_size must be positive.")

        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._torch_generator = torch.Generator(device="cpu")
        self._torch_generator.manual_seed(self.seed + 1729)

        self.num_seen_examples = 0
        self.examples: Optional[torch.Tensor] = None
        self.labels: Optional[torch.Tensor] = None
        self.logits: Optional[torch.Tensor] = None
        self.uids: Optional[torch.Tensor] = None
        self._size = 0

    def __len__(self) -> int:
        return int(self._size)

    def is_empty(self) -> bool:
        return self._size == 0

    def _ensure_storage(
        self,
        example: torch.Tensor,
        label: torch.Tensor,
        logit: Optional[torch.Tensor],
    ) -> None:
        if self.examples is None:
            self.examples = torch.empty(
                (self.buffer_size, *example.shape), dtype=example.dtype, device="cpu"
            )
            self.labels = torch.empty((self.buffer_size,), dtype=torch.long, device="cpu")
            self.uids = torch.empty((self.buffer_size,), dtype=torch.long, device="cpu")

        if logit is not None and self.logits is None:
            self.logits = torch.empty(
                (self.buffer_size, *logit.shape), dtype=logit.dtype, device="cpu"
            )

    def add_data(
        self,
        examples: torch.Tensor,
        labels: torch.Tensor,
        logits: Optional[torch.Tensor] = None,
    ) -> None:
        examples = examples.detach().cpu()
        labels = labels.detach().cpu().long()
        if logits is not None:
            logits = logits.detach().cpu()

        if examples.size(0) != labels.size(0):
            raise ValueError("examples and labels must have the same batch size.")
        if logits is not None and logits.size(0) != examples.size(0):
            raise ValueError("logits and examples must have the same batch size.")

        for row in range(examples.size(0)):
            example = examples[row]
            label = labels[row]
            logit = None if logits is None else logits[row]
            self._ensure_storage(example, label, logit)

            stream_index = self.num_seen_examples
            self.num_seen_examples += 1
            uid = int(stream_index)

            if self._size < self.buffer_size:
                buffer_index = self._size
                self._size += 1
            else:
                candidate = self._rng.randint(0, stream_index)
                if candidate >= self.buffer_size:
                    continue
                buffer_index = candidate

            self.examples[buffer_index].copy_(example)
            self.labels[buffer_index] = label
            self.uids[buffer_index] = uid
            if logit is not None:
                if self.logits is None:
                    raise RuntimeError("Logit storage was not initialized.")
                self.logits[buffer_index].copy_(logit)

    @staticmethod
    def _apply_transform_batch(examples: torch.Tensor, transform) -> torch.Tensor:
        if transform is None:
            return examples.clone()
        return torch.stack([transform(x) for x in examples], dim=0)

    def _sample_indices(
        self,
        batch_size: int,
        weights: Optional[torch.Tensor] = None,
        replacement: bool = False,
    ) -> torch.Tensor:
        if self.is_empty():
            raise RuntimeError("Cannot sample from an empty buffer.")

        n = len(self)
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if weights is None:
            if replacement or batch_size > n:
                return torch.randint(0, n, (batch_size,), generator=self._torch_generator)
            return torch.randperm(n, generator=self._torch_generator)[:batch_size]

        weights = torch.as_tensor(weights, dtype=torch.float64, device="cpu")
        if weights.numel() != n:
            raise ValueError(f"weights must contain {n} values, got {weights.numel()}.")
        if torch.any(weights < 0) or not torch.isfinite(weights).all():
            raise ValueError("weights must be finite and non-negative.")
        if float(weights.sum()) <= 0.0:
            weights = torch.ones_like(weights)
        weights = weights / weights.sum()

        return torch.multinomial(
            weights,
            num_samples=batch_size,
            replacement=True if replacement or batch_size > n else False,
            generator=self._torch_generator,
        )

    def sample(
        self,
        batch_size: int,
        device,
        transform=None,
        return_logits: bool = False,
        weights: Optional[torch.Tensor] = None,
        replacement: bool = False,
        return_indices: bool = False,
        return_uids: bool = False,
    ):
        indices = self._sample_indices(
            batch_size=batch_size,
            weights=weights,
            replacement=replacement,
        )

        raw_x = self.examples[indices]
        x = self._apply_transform_batch(raw_x, transform).to(device)
        y = self.labels[indices].to(device)

        output = [x, y]
        if return_logits:
            old_logits = None
            if self.logits is not None:
                old_logits = self.logits[indices].to(device)
            output.append(old_logits)
        if return_indices:
            output.append(indices.clone())
        if return_uids:
            output.append(self.uids[indices].clone())
        return tuple(output)

    def get_all(self, include_uids: bool = False):
        if self.is_empty():
            raise RuntimeError("Buffer is empty.")
        x = self.examples[: self._size].clone()
        y = self.labels[: self._size].clone()
        logits = None if self.logits is None else self.logits[: self._size].clone()
        if include_uids:
            return x, y, logits, self.uids[: self._size].clone()
        return x, y, logits

    def state_dict(self):
        return {
            "buffer_size": self.buffer_size,
            "seed": self.seed,
            "num_seen_examples": self.num_seen_examples,
            "size": self._size,
            "examples": None if self.examples is None else self.examples[: self._size].clone(),
            "labels": None if self.labels is None else self.labels[: self._size].clone(),
            "logits": None if self.logits is None else self.logits[: self._size].clone(),
            "uids": None if self.uids is None else self.uids[: self._size].clone(),
            "python_rng_state": self._rng.getstate(),
            "torch_rng_state": self._torch_generator.get_state(),
        }
