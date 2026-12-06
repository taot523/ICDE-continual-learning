from .split_cifar10 import get_split_cifar10_tasks
from .split_cifar100 import get_split_cifar100_tasks
from .split_tinyimagenet import get_split_tinyimagenet_tasks

__all__ = [
    "get_split_cifar10_tasks",
    "get_split_cifar100_tasks",
    "get_split_tinyimagenet_tasks",
]
