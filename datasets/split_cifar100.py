from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from utils.seed import seed_worker


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class ClassSubset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        classes: Tuple[int, ...],
        not_aug_dataset: Optional[Dataset] = None,
    ):
        self.base_dataset = base_dataset
        self.not_aug_dataset = not_aug_dataset
        self.classes = tuple(int(class_id) for class_id in classes)

        targets = getattr(base_dataset, "targets")
        if not torch.is_tensor(targets):
            targets = torch.tensor(targets, dtype=torch.long)

        mask = torch.zeros_like(targets, dtype=torch.bool)
        for class_id in self.classes:
            mask |= targets == int(class_id)

        self.indices = torch.nonzero(mask, as_tuple=False).flatten().tolist()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[int(index)]
        x, y = self.base_dataset[source_index]

        if self.not_aug_dataset is None:
            return x, int(y)

        not_aug_x, raw_y = self.not_aug_dataset[source_index]
        if int(raw_y) != int(y):
            raise RuntimeError(
                "Augmented and not-augmented CIFAR100 labels are misaligned."
            )
        return x, int(y), not_aug_x


def build_cifar100_train_transform():
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def build_cifar100_test_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def build_cifar100_replay_transform():
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def build_cifar100_rem_transform():
    """Moderately strong label-preserving augmentation for REM-v1 dreams.

    It is intentionally stronger than ordinary ER replay but much lighter than
    generic RandAugment policies. The REM semantic guard and self-information
    selector decide which candidate view is actually consolidated.
    """
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(
                32,
                scale=(0.75, 1.0),
                ratio=(0.90, 1.10),
            ),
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
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def build_cifar100_buffer_eval_transform():
    return transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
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


def _build_class_splits(
    num_tasks: int,
    class_order: Optional[Sequence[int]] = None,
) -> List[Tuple[int, ...]]:
    num_tasks = int(num_tasks)
    if num_tasks <= 0 or 100 % num_tasks != 0:
        raise ValueError("num_tasks must be a positive divisor of 100.")

    if class_order is None:
        order = list(range(100))
    else:
        order = [int(c) for c in class_order]
        if len(order) != 100 or sorted(order) != list(range(100)):
            raise ValueError("class_order must be a permutation of 0..99.")

    classes_per_task = 100 // num_tasks
    return [
        tuple(order[start:start + classes_per_task])
        for start in range(0, 100, classes_per_task)
    ]


def get_split_cifar100_tasks(
    data_root: str,
    batch_size: int,
    test_batch_size: int,
    num_workers: int = 0,
    download: bool = True,
    run_seed: int = 0,
    num_tasks: int = 10,
    class_order: Optional[Sequence[int]] = None,
) -> List[Dict]:
    """
    Default protocol:
        Split CIFAR100, 10 tasks x 10 classes/task.

    class_order defaults to [0, 1, ..., 99] so the split is fixed across seeds.
    Set num_tasks=20 later if a 20-task ablation is desired.
    """
    train_transform = build_cifar100_train_transform()
    test_transform = build_cifar100_test_transform()
    not_aug_transform = transforms.ToTensor()

    train_base = datasets.CIFAR100(
        root=data_root,
        train=True,
        download=download,
        transform=train_transform,
    )
    not_aug_base = datasets.CIFAR100(
        root=data_root,
        train=True,
        download=download,
        transform=not_aug_transform,
    )
    memory_base = datasets.CIFAR100(
        root=data_root,
        train=True,
        download=download,
        transform=test_transform,
    )
    test_base = datasets.CIFAR100(
        root=data_root,
        train=False,
        download=download,
        transform=test_transform,
    )

    class_splits = _build_class_splits(
        num_tasks=num_tasks,
        class_order=class_order,
    )

    tasks: List[Dict] = []
    for task_id, classes in enumerate(class_splits):
        train_dataset = ClassSubset(
            train_base,
            classes,
            not_aug_dataset=not_aug_base,
        )
        memory_dataset = ClassSubset(memory_base, classes)
        test_dataset = ClassSubset(test_base, classes)

        train_seed = int(run_seed) + 1000 * int(task_id) + 11
        test_seed = int(run_seed) + 1000 * int(task_id) + 29

        tasks.append(
            {
                "task_id": int(task_id),
                "classes": tuple(classes),
                "train_dataset": train_dataset,
                "memory_dataset": memory_dataset,
                "test_dataset": test_dataset,
                "train_loader": _make_loader(
                    train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=num_workers,
                    seed=train_seed,
                ),
                "test_loader": _make_loader(
                    test_dataset,
                    batch_size=test_batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    seed=test_seed,
                ),
                "replay_transform": build_cifar100_replay_transform(),
                "buffer_eval_transform": build_cifar100_buffer_eval_transform(),
                "rem_transform": build_cifar100_rem_transform(),
            }
        )

    return tasks
