from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Iterable, Optional

import torch


def synchronize(device) -> None:
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class StageTimer:
    """CUDA-synchronized wall-clock timer.

    CUDA kernels are asynchronous.  A plain perf_counter around a GPU call can
    severely underestimate runtime, so every efficiency stage synchronizes at
    both boundaries when CUDA is used.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.elapsed = 0.0
        self._start = None

    def start(self):
        synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def stop(self) -> float:
        if self._start is None:
            return 0.0
        synchronize(self.device)
        self.elapsed = float(time.perf_counter() - self._start)
        self._start = None
        return self.elapsed

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


@contextmanager
def timed(device):
    timer = StageTimer(device).start()
    try:
        yield timer
    finally:
        timer.stop()


def tensor_nbytes(value) -> int:
    if value is None or not torch.is_tensor(value):
        return 0
    return int(value.numel() * value.element_size())


def model_parameter_stats(model) -> Dict[str, float]:
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    bytes_ = sum(tensor_nbytes(p) for p in model.parameters())
    return {
        "model_parameters": int(total),
        "trainable_parameters": int(trainable),
        "model_parameter_bytes": int(bytes_),
        "model_parameter_mb": float(bytes_) / (1024.0 ** 2),
    }


def buffer_storage_stats(buffer) -> Dict[str, float]:
    """Actual persistent CPU tensor allocation owned by the replay buffer.

    ReservoirBuffer preallocates capacity on the first insertion, so reporting
    tensor allocation (rather than only the occupied prefix) reflects real
    persistent memory consumption of the run.
    """
    fields = ["examples", "labels", "logits", "uids"]
    by_field = {name: tensor_nbytes(getattr(buffer, name, None)) for name in fields}
    total = int(sum(by_field.values()))
    result = {
        "buffer_storage_bytes": total,
        "buffer_storage_mb": float(total) / (1024.0 ** 2),
        "buffer_size_current": int(len(buffer)),
        "buffer_size_capacity": int(getattr(buffer, "buffer_size", len(buffer))),
    }
    for name, value in by_field.items():
        result[f"buffer_{name}_bytes"] = int(value)
    return result


def cuda_memory_stats(device) -> Dict[str, float]:
    device = torch.device(device)
    if not torch.cuda.is_available() or device.type != "cuda":
        return {
            "peak_gpu_allocated_bytes": 0,
            "peak_gpu_reserved_bytes": 0,
            "peak_gpu_allocated_mb": 0.0,
            "peak_gpu_reserved_mb": 0.0,
            "gpu_allocated_end_bytes": 0,
            "gpu_reserved_end_bytes": 0,
        }
    synchronize(device)
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    alloc_end = int(torch.cuda.memory_allocated(device))
    reserved_end = int(torch.cuda.memory_reserved(device))
    return {
        "peak_gpu_allocated_bytes": peak_alloc,
        "peak_gpu_reserved_bytes": peak_reserved,
        "peak_gpu_allocated_mb": float(peak_alloc) / (1024.0 ** 2),
        "peak_gpu_reserved_mb": float(peak_reserved) / (1024.0 ** 2),
        "gpu_allocated_end_bytes": alloc_end,
        "gpu_reserved_end_bytes": reserved_end,
    }


def reset_cuda_peak_memory(device) -> None:
    device = torch.device(device)
    if torch.cuda.is_available() and device.type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _iter_test_batches(tasks) -> Iterable:
    for task in tasks:
        loader = task["test_loader"]
        for batch in loader:
            yield batch


def benchmark_inference(
    model,
    tasks,
    device,
    warmup_batches: int = 5,
    measure_batches: int = 20,
) -> Dict[str, float]:
    """Measure pure model-forward latency on real test batches.

    DataLoader and host->device transfer time are intentionally excluded.  This
    answers whether the proposed sleep-only method changes deployment cost.
    """
    device = torch.device(device)
    warmup_batches = max(int(warmup_batches), 0)
    measure_batches = max(int(measure_batches), 1)

    was_training = model.training
    model.eval()
    batch_iter = iter(_iter_test_batches(tasks))

    def _next_x():
        try:
            batch = next(batch_iter)
        except StopIteration:
            return None
        x = batch[0].to(device, non_blocking=False)
        return x

    with torch.no_grad():
        for _ in range(warmup_batches):
            x = _next_x()
            if x is None:
                break
            _ = model(x)
        synchronize(device)

        total_time = 0.0
        total_images = 0
        measured = 0
        for _ in range(measure_batches):
            x = _next_x()
            if x is None:
                break
            synchronize(device)
            start = time.perf_counter()
            _ = model(x)
            synchronize(device)
            total_time += float(time.perf_counter() - start)
            total_images += int(x.size(0))
            measured += 1

    if was_training:
        model.train()

    return {
        "inference_measured_batches": int(measured),
        "inference_measured_images": int(total_images),
        "inference_forward_time_sec": float(total_time),
        "inference_ms_per_image": (
            1000.0 * float(total_time) / float(total_images)
            if total_images > 0 else float("nan")
        ),
        "inference_images_per_sec": (
            float(total_images) / float(total_time)
            if total_time > 0.0 else float("nan")
        ),
    }

class NullTimer:
    def __init__(self):
        self.elapsed = 0.0
    def start(self):
        self.elapsed = 0.0
        return self
    def stop(self):
        return 0.0
    def __enter__(self):
        return self.start()
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


def make_timer(device, enabled: bool):
    return StageTimer(device) if bool(enabled) else NullTimer()
