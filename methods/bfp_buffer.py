from __future__ import annotations

import random
from collections import defaultdict

import torch

from .replay_buffer import ReservoirBuffer


class BalancedReservoirBuffer(ReservoirBuffer):
    """Class-Balanced Reservoir Sampling (CBRS/BRS) used with BFP.

    This follows the canonical full-class logic used by CBRS:
      1) fill memory normally;
      2) once full, classes that are (or have been) the largest memory class
         are marked ``full``;
      3) an incoming example from a non-full class replaces a random example
         from a currently largest class;
      4) an incoming example from a full class is handled by reservoir
         sampling *within that class*, with acceptance probability m_c / n_c.

    ``n_c`` is the number of stream examples of class c seen so far and
    ``m_c`` is the number currently stored.  UIDs keep the same semantics as
    the project's ReservoirBuffer.
    """

    def __init__(self, buffer_size: int, seed: int = 0):
        super().__init__(buffer_size=buffer_size, seed=seed)
        self._class_seen = defaultdict(int)
        self._full_classes = set()

    def _memory_counts(self):
        if self.is_empty():
            return {}
        labels = self.labels[: self._size]
        unique, counts = torch.unique(labels, return_counts=True)
        return {int(c): int(n) for c, n in zip(unique.tolist(), counts.tolist())}

    def _mark_current_largest_as_full(self):
        counts = self._memory_counts()
        if not counts:
            return
        max_count = max(counts.values())
        self._full_classes.update(c for c, n in counts.items() if n == max_count)

    def add_data(self, examples: torch.Tensor, labels: torch.Tensor, logits=None) -> None:
        if logits is not None:
            raise ValueError("BFP class-balanced reservoir does not store trajectory logits.")

        examples = examples.detach().cpu()
        labels = labels.detach().cpu().long()
        if examples.size(0) != labels.size(0):
            raise ValueError("examples and labels must have the same batch size.")

        for row in range(examples.size(0)):
            example = examples[row]
            label = labels[row]
            cls = int(label.item())

            self._ensure_storage(example, label, None)
            stream_index = self.num_seen_examples
            self.num_seen_examples += 1
            uid = int(stream_index)
            self._class_seen[cls] += 1

            # Phase 1: memory has free slots.
            if self._size < self.buffer_size:
                idx = self._size
                self._size += 1
                self.examples[idx].copy_(example)
                self.labels[idx] = label
                self.uids[idx] = uid
                if self._size == self.buffer_size:
                    self._mark_current_largest_as_full()
                continue

            # Phase 2: memory is full.
            counts = self._memory_counts()
            max_count = max(counts.values())
            largest_classes = [c for c, n in counts.items() if n == max_count]
            self._full_classes.update(largest_classes)

            if cls not in self._full_classes:
                # A not-yet-full class is allowed to expand by evicting from a
                # current largest class.
                evict_cls = int(largest_classes[self._rng.randrange(len(largest_classes))])
                candidates = torch.nonzero(
                    self.labels[: self._size] == evict_cls, as_tuple=False
                ).view(-1).tolist()
                idx = int(candidates[self._rng.randrange(len(candidates))])
                self.examples[idx].copy_(example)
                self.labels[idx] = label
                self.uids[idx] = uid
                self._mark_current_largest_as_full()
                continue

            # Full class: class-conditioned reservoir sampling.
            class_indices = torch.nonzero(
                self.labels[: self._size] == cls, as_tuple=False
            ).view(-1).tolist()
            m_c = len(class_indices)
            n_c = int(self._class_seen[cls])
            if m_c <= 0:
                # Defensive fallback; normally impossible for a full class.
                continue
            if self._rng.random() <= (float(m_c) / float(max(n_c, 1))):
                idx = int(class_indices[self._rng.randrange(m_c)])
                self.examples[idx].copy_(example)
                self.labels[idx] = label
                self.uids[idx] = uid

    def state_dict(self):
        state = super().state_dict()
        state.update({
            "class_seen": dict(self._class_seen),
            "full_classes": sorted(int(c) for c in self._full_classes),
        })
        return state
