DEFAULTS = {
    "dataset": "cifar100",
    "method": "er",
    "buffer_size": 1000,
    "epochs_per_task": 50,
    "batch_size": 32,
    "replay_batch_size": 32,
    "test_batch_size": 256,
    "num_workers": 0,
    "cifar100_num_tasks": 10,
    "tiny_processed_subdir": "TINYIMG/processed",
    "tiny_num_tasks": 10,

    # Class-balanced NREM consolidation.
    "sleep_mode": "none",
    "nrem_passes": 2.0,
    "nrem_batch_size": 32,
    "nrem_lr_ratio": 0.1,
    "nrem_freeze_bn": True,
    "sleep_grad_clip_norm": 0.0,

    # REM consolidation and selection controls on old classes.
    "rem_passes": 1.0,
    "rem_batch_size": 32,
    "rem_lr_ratio": 0.05,
    "rem_freeze_bn": True,
    "rem_candidates_per_source": 10,
    "rem_gaussian_shrinkage": 0.10,
    "rem_var_floor_ratio": 0.01,
    "rem_reference_batch_size": 128,

    "diagnostics": True,
    "diagnostic_batch_size": 128,
}


def paper_protocol(dataset, method, buffer_size):
    """Default settings for the experimental conditions in Appendix A."""
    tiny = dataset == "tinyimagenet"
    small_tiny = tiny and buffer_size <= 500
    epochs = 50
    lr = 0.1 if method in {"er", "erace"} else 0.03
    milestones = ()
    if method in {"er", "derpp"}:
        if tiny:
            epochs = 100 if small_tiny else 50
            lr = 0.03 if small_tiny or method == "derpp" else 0.1
            milestones = (35, 60, 75) if small_tiny else (35, 45)
        elif dataset == "cifar100":
            milestones = (35, 45)
    elif method == "erace" and tiny:
        epochs = 100 if small_tiny else 50
        lr = 0.03
    elif method == "sarl":
        epochs = 100 if tiny else 50
        milestones = (70, 90) if tiny else ((38,) if dataset == "cifar10" else (35, 45))

    return {
        "epochs_per_task": epochs,
        "lr": lr,
        "wake_lr_milestones": list(milestones),
        "derpp_alpha": 0.2 if (dataset == "cifar10" and buffer_size == 500) or small_tiny else 0.1,
        "derpp_beta": 0.5,
        "derpp_buffer_policy": "paper_repeat" if tiny else "one_pass",
        "erace_use_cosine_classifier": not tiny,
        "sarl_buffer_policy": "paper_repeat" if tiny else "one_pass",
        "nrem_lr_ratio": 0.05 if tiny else 0.10,
        "rem_lr_ratio": 0.025 if tiny else 0.05,
        "sleep_grad_clip_norm": 5.0 if tiny else 0.0,
    }
