import argparse

from datasets.split_tinyimagenet import get_split_tinyimagenet_tasks


def main():
    p = argparse.ArgumentParser(
        description=(
            "Validate aimagelab-ta TinyImageNet processed storage shards and the final "
            "10-task x 20-class continual-learning split."
        )
    )
    p.add_argument("--data_root", default="./data")
    p.add_argument("--tiny_processed_subdir", default="TINYIMG/processed")
    p.add_argument("--tiny_num_tasks", type=int, default=10)
    args = p.parse_args()

    tasks = get_split_tinyimagenet_tasks(
        data_root=args.data_root,
        batch_size=4,
        test_batch_size=8,
        num_workers=0,
        run_seed=0,
        processed_subdir=args.tiny_processed_subdir,
        num_tasks=args.tiny_num_tasks,
    )

    print("\nTinyImageNet processed-data / CL split check")
    print("task  classes       train   val    image_shape")
    for task in tasks:
        train_ds = task["train_dataset"]
        val_ds = task["test_dataset"]
        classes = task["classes"]
        print(
            f"{task['task_id'] + 1:>4}  {classes[0]:>3}-{classes[-1]:<3}  "
            f"{len(train_ds):>7} {len(val_ds):>6}  {str(train_ds.image_shape):>12}"
        )

    all_classes = [c for t in tasks for c in t["classes"]]
    assert sorted(all_classes) == list(range(200)), "Global labels are not exactly 0..199."
    assert len(tasks) == args.tiny_num_tasks
    expected_cpt = 200 // args.tiny_num_tasks
    assert all(len(t["classes"]) == expected_cpt for t in tasks)

    print(
        f"\nPASS: 20 processed storage shards -> {args.tiny_num_tasks} CL tasks x "
        f"{expected_cpt} classes; global labels are exactly 0..199."
    )
    print("No raw TinyImageNet re-download is required.")


if __name__ == "__main__":
    main()
