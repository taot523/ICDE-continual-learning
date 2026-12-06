def make_run_name(dataset: str, method: str, sleep_mode: str, buffer_size: int, seed: int, tiny_num_tasks: int = 10) -> str:
    dataset = str(dataset)
    if dataset == "tinyimagenet":
        return (
            f"tinyimagenet_t{int(tiny_num_tasks)}_{method}_{sleep_mode}_"
            f"m{int(buffer_size)}_seed{int(seed)}_v8121"
        )
    # Keep existing CIFAR paper-data names reusable.
    return f"{dataset}_{method}_{sleep_mode}_m{int(buffer_size)}_seed{int(seed)}_v811"
