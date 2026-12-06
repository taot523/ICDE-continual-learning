from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils.seed import seed_worker


# Common Tiny-ImageNet channel statistics for 64x64 RGB images.
TINYIMAGENET_MEAN = (0.4802, 0.4481, 0.3975)
TINYIMAGENET_STD = (0.2302, 0.2265, 0.2262)
NUM_CLASSES = 200
DEFAULT_NUM_TASKS = 10


class ProcessedTinyTaskDataset(Dataset):
    """Task view over the full preprocessed TinyImageNet storage.

    The 20 x/y files under ``processed`` are treated as *storage shards*, not
    continual-learning tasks.  All shards are concatenated once, and each CL
    task is then defined by a global-label range.

    Images are kept as shared uint8 tensors to avoid copying the full 100k
    image archive for every task. ``indices`` selects the examples belonging
    to this task. Training returns ``(augmented_x, y, raw_x)`` so the replay
    buffer behavior stays identical to CIFAR.
    """

    def __init__(
        self,
        all_images: torch.Tensor,
        all_labels: torch.Tensor,
        indices: torch.Tensor,
        transform=None,
        return_not_aug: bool = False,
    ):
        if all_images.ndim != 4 or all_images.size(1) != 3:
            raise ValueError(f"Expected images [N,3,H,W], got {tuple(all_images.shape)}")
        if all_labels.ndim != 1 or all_labels.numel() != all_images.size(0):
            raise ValueError(
                f"Image/label mismatch: images={all_images.size(0)} labels={all_labels.numel()}"
            )
        if all_images.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 image storage, got {all_images.dtype}")

        self._all_images = all_images
        self._all_labels = all_labels.long()
        self.indices = indices.reshape(-1).long().contiguous()
        self.labels = self._all_labels[self.indices].clone().long()
        self.targets = self.labels
        self.transform = transform
        self.return_not_aug = bool(return_not_aug)
        self.image_shape = tuple(int(x) for x in all_images.shape[1:])

    def __len__(self):
        return int(self.indices.numel())

    def __getitem__(self, index):
        src_index = int(self.indices[int(index)].item())
        raw = self._all_images[src_index].float().div(255.0)
        x = raw.clone() if self.transform is None else self.transform(raw)
        y = int(self._all_labels[src_index].item())
        if self.return_not_aug:
            return x, y, raw.clone()
        return x, y


def build_tinyimagenet_train_transform():
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(TINYIMAGENET_MEAN, TINYIMAGENET_STD),
        ]
    )


def build_tinyimagenet_test_transform():
    return transforms.Normalize(TINYIMAGENET_MEAN, TINYIMAGENET_STD)


def build_tinyimagenet_replay_transform():
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(TINYIMAGENET_MEAN, TINYIMAGENET_STD),
        ]
    )


def build_tinyimagenet_rem_transform():
    """Moderately strong, label-preserving REM dream augmentation at 64x64."""
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(64, scale=(0.75, 1.0), ratio=(0.90, 1.10)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.30,
                        contrast=0.30,
                        saturation=0.30,
                        hue=0.05,
                    )
                ],
                p=0.80,
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(TINYIMAGENET_MEAN, TINYIMAGENET_STD),
        ]
    )


def build_tinyimagenet_buffer_eval_transform():
    return transforms.Normalize(TINYIMAGENET_MEAN, TINYIMAGENET_STD)


def _make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        worker_init_fn=seed_worker if int(num_workers) > 0 else None,
        generator=generator,
    )


def _natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(x) if x.isdigit() else x for x in parts]


def _discover_processed_files(processed_root: Path) -> Dict[str, List[Path]]:
    """Find the 20 TinyImageNet *storage shards* for each array kind."""
    if not processed_root.exists():
        raise FileNotFoundError(
            f"TinyImageNet processed directory not found: {processed_root}. "
            "Expected e.g. ./data/TINYIMG/processed."
        )

    kinds = {"x_train": [], "y_train": [], "x_val": [], "y_val": []}
    for path in processed_root.iterdir():
        if not path.is_file():
            continue
        lower = path.name.lower()
        for kind in kinds:
            if kind in lower:
                kinds[kind].append(path)
                break

    for kind, paths in kinds.items():
        paths.sort(key=_natural_key)
        if len(paths) != 20:
            names = [p.name for p in paths[:8]]
            raise RuntimeError(
                f"Expected exactly 20 processed storage files containing '{kind}' in {processed_root}, "
                f"found {len(paths)}. Examples: {names}"
            )
    return kinds


def _load_object(path: Path):
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth", ".bin", ""}:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        obj = np.load(path, allow_pickle=False)
        if len(obj.files) != 1:
            raise ValueError(f"{path} contains multiple arrays: {obj.files}")
        return obj[obj.files[0]]
    if suffix in {".pkl", ".pickle"}:
        with path.open("rb") as f:
            return pickle.load(f)
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Unsupported processed TinyImageNet file format: {path}") from exc


def _unwrap_array(obj, path: Path):
    if isinstance(obj, dict):
        for key in ["data", "images", "x", "labels", "targets", "y"]:
            if key in obj:
                return obj[key]
        if len(obj) == 1:
            return next(iter(obj.values()))
        raise ValueError(f"Cannot infer tensor from dict stored in {path}; keys={list(obj.keys())}")
    return obj


def _as_labels(obj, path: Path) -> torch.Tensor:
    obj = _unwrap_array(obj, path)
    labels = obj.detach().cpu() if torch.is_tensor(obj) else torch.as_tensor(obj)
    return labels.reshape(-1).long()


def _as_raw_images(obj, path: Path) -> Tuple[torch.Tensor, str]:
    obj = _unwrap_array(obj, path)
    x = obj.detach().cpu() if torch.is_tensor(obj) else torch.as_tensor(obj)

    if x.ndim != 4:
        raise ValueError(f"Expected 4-D image tensor in {path}, got shape={tuple(x.shape)}")
    if x.shape[1] in {1, 3}:
        pass
    elif x.shape[-1] in {1, 3}:
        x = x.permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Cannot infer channel dimension for {path}: shape={tuple(x.shape)}")
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)

    original_dtype = x.dtype
    x = x.float()
    xmin = float(x.min().item())
    xmax = float(x.max().item())

    if original_dtype == torch.uint8:
        x_uint8 = x.to(torch.uint8)
        fmt = "uint8"
    elif xmin >= 0.0 and xmax > 1.5 and xmax <= 255.0 + 1e-3:
        x_uint8 = x.round().clamp(0, 255).to(torch.uint8)
        fmt = "0_255"
    elif xmin >= -1e-6 and xmax <= 1.0 + 1e-6:
        x_uint8 = x.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        fmt = "raw_0_1_quantized_to_uint8"
    elif xmin >= -5.0 and xmax <= 5.0:
        mean = torch.tensor(TINYIMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(TINYIMAGENET_STD).view(1, 3, 1, 1)
        raw01 = (x * std + mean).clamp(0.0, 1.0)
        x_uint8 = raw01.mul(255.0).round().to(torch.uint8)
        fmt = "auto_denormalized_quantized_to_uint8"
    else:
        raise ValueError(
            f"Unexpected image value range in {path}: [{xmin:.4f}, {xmax:.4f}]. "
            "Expected raw [0,1], uint8/[0,255], or approximately normalized values."
        )
    return x_uint8.contiguous(), fmt


def _validate_global_labels(y_train: torch.Tensor, y_val: torch.Tensor):
    train_classes = sorted(int(x) for x in torch.unique(y_train).tolist())
    val_classes = sorted(int(x) for x in torch.unique(y_val).tolist())
    expected = list(range(NUM_CLASSES))
    if train_classes != expected or val_classes != expected:
        raise ValueError(
            "The standard 10-task TinyImageNet protocol requires global labels 0..199 after "
            "concatenating the 20 processed storage shards.\n"
            f"train unique: {train_classes[:20]} ... count={len(train_classes)}\n"
            f"val unique:   {val_classes[:20]} ... count={len(val_classes)}\n"
            "The aimagelab-ta/tinyimg processed archive is expected to contain global labels. "
            "Do not remap each storage file independently, because those files are not CL tasks."
        )


def get_split_tinyimagenet_tasks(
    data_root: str,
    batch_size: int,
    test_batch_size: int,
    num_workers: int = 0,
    run_seed: int = 0,
    processed_subdir: str = "TINYIMG/processed",
    num_tasks: int = DEFAULT_NUM_TASKS,
) -> List[Dict]:
    """Load TinyImageNet-200 from 20 processed storage shards and make CL tasks.

    Final paper protocol defaults to 10 tasks x 20 classes:
        task 1:   labels 0..19
        task 2:   labels 20..39
        ...
        task 10:  labels 180..199

    The 20 x_train/y_train/x_val/y_val files under ``processed`` are storage
    shards only. They are concatenated before continual-learning task splits
    are created. No raw TinyImageNet re-download is required.
    """
    num_tasks = int(num_tasks)
    if num_tasks <= 0 or NUM_CLASSES % num_tasks != 0:
        raise ValueError(f"num_tasks must divide {NUM_CLASSES}, got {num_tasks}")
    classes_per_task = NUM_CLASSES // num_tasks

    processed_root = Path(data_root) / processed_subdir
    files = _discover_processed_files(processed_root)

    train_images_parts: List[torch.Tensor] = []
    train_label_parts: List[torch.Tensor] = []
    val_images_parts: List[torch.Tensor] = []
    val_label_parts: List[torch.Tensor] = []
    detected_formats = []

    for shard_id in range(20):
        xtr, fmt_tr = _as_raw_images(_load_object(files["x_train"][shard_id]), files["x_train"][shard_id])
        ytr = _as_labels(_load_object(files["y_train"][shard_id]), files["y_train"][shard_id])
        xva, fmt_va = _as_raw_images(_load_object(files["x_val"][shard_id]), files["x_val"][shard_id])
        yva = _as_labels(_load_object(files["y_val"][shard_id]), files["y_val"][shard_id])
        if xtr.size(0) != ytr.numel():
            raise ValueError(f"Storage shard {shard_id + 1} train mismatch: x={xtr.size(0)} y={ytr.numel()}")
        if xva.size(0) != yva.numel():
            raise ValueError(f"Storage shard {shard_id + 1} val mismatch: x={xva.size(0)} y={yva.numel()}")
        train_images_parts.append(xtr)
        train_label_parts.append(ytr)
        val_images_parts.append(xva)
        val_label_parts.append(yva)
        detected_formats.extend([fmt_tr, fmt_va])

    # Important: storage shards are concatenated first; only labels define CL tasks.
    x_train_all = torch.cat(train_images_parts, dim=0).contiguous()
    y_train_all = torch.cat(train_label_parts, dim=0).long().contiguous()
    x_val_all = torch.cat(val_images_parts, dim=0).contiguous()
    y_val_all = torch.cat(val_label_parts, dim=0).long().contiguous()
    del train_images_parts, train_label_parts, val_images_parts, val_label_parts

    _validate_global_labels(y_train_all, y_val_all)

    train_transform = build_tinyimagenet_train_transform()
    test_transform = build_tinyimagenet_test_transform()
    replay_transform = build_tinyimagenet_replay_transform()
    rem_transform = build_tinyimagenet_rem_transform()
    eval_transform = build_tinyimagenet_buffer_eval_transform()

    tasks: List[Dict] = []
    for task_id in range(num_tasks):
        class_start = task_id * classes_per_task
        class_end = class_start + classes_per_task
        classes = tuple(range(class_start, class_end))

        train_mask = (y_train_all >= class_start) & (y_train_all < class_end)
        val_mask = (y_val_all >= class_start) & (y_val_all < class_end)
        train_indices = torch.nonzero(train_mask, as_tuple=False).flatten()
        val_indices = torch.nonzero(val_mask, as_tuple=False).flatten()
        if train_indices.numel() == 0 or val_indices.numel() == 0:
            raise RuntimeError(
                f"TinyImageNet task {task_id + 1} ({class_start}-{class_end - 1}) is empty: "
                f"train={train_indices.numel()} val={val_indices.numel()}"
            )

        train_dataset = ProcessedTinyTaskDataset(
            x_train_all, y_train_all, train_indices,
            transform=train_transform, return_not_aug=True,
        )
        memory_dataset = ProcessedTinyTaskDataset(
            x_train_all, y_train_all, train_indices,
            transform=test_transform, return_not_aug=False,
        )
        test_dataset = ProcessedTinyTaskDataset(
            x_val_all, y_val_all, val_indices,
            transform=test_transform, return_not_aug=False,
        )

        train_seed = int(run_seed) + 1000 * int(task_id) + 11
        test_seed = int(run_seed) + 1000 * int(task_id) + 29
        tasks.append(
            {
                "task_id": int(task_id),
                "classes": classes,
                "train_dataset": train_dataset,
                "memory_dataset": memory_dataset,
                "test_dataset": test_dataset,
                "train_loader": _make_loader(
                    train_dataset, batch_size, True, num_workers, train_seed
                ),
                "test_loader": _make_loader(
                    test_dataset, test_batch_size, False, num_workers, test_seed
                ),
                "replay_transform": replay_transform,
                "buffer_eval_transform": eval_transform,
                "rem_transform": rem_transform,
                "storage_shards": 20,
                "class_range": (class_start, class_end - 1),
                "label_strategy": "global_labels_0_199_split_by_class_range",
            }
        )

    formats = sorted(set(detected_formats))
    print(
        f"Loaded TinyImageNet-200 from {processed_root}: 20 storage shards -> "
        f"{num_tasks} CL tasks x {classes_per_task} classes, "
        f"image_formats={formats}, labels=global_0_199"
    )
    print(
        f"Task1 classes=0-{classes_per_task - 1}; "
        f"Task{num_tasks} classes={NUM_CLASSES - classes_per_task}-{NUM_CLASSES - 1}"
    )
    return tasks
