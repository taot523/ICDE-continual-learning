import torch
import torch.nn.functional as F


def train_er_epoch(
    model,
    loader,
    buffer,
    optimizer,
    device,
    replay_batch_size,
    replay_transform,
    update_buffer: bool = False,
):
    """Train one ER epoch.

    update_buffer should normally be True only for the first epoch of a task so
    each training example enters the reservoir stream exactly once.
    """
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch in loader:
        if len(batch) < 3:
            raise RuntimeError("ER training requires (augmented_x, y, not_aug_x).")

        x_cpu, y_cpu, not_aug_cpu = batch[0], batch[1], batch[2]
        x = x_cpu.to(device)
        y = y_cpu.to(device)

        optimizer.zero_grad(set_to_none=True)

        if buffer.is_empty():
            joint_x = x
            joint_y = y
        else:
            replay_x, replay_y = buffer.sample(
                replay_batch_size,
                device,
                transform=replay_transform,
                return_logits=False,
            )
            joint_x = torch.cat([x, replay_x], dim=0)
            joint_y = torch.cat([y, replay_y], dim=0)

        logits = model(joint_x)
        loss = F.cross_entropy(logits, joint_y)
        loss.backward()
        optimizer.step()

        if update_buffer:
            buffer.add_data(
                examples=not_aug_cpu,
                labels=y_cpu,
                logits=None,
            )

        total_loss += float(loss.item()) * joint_y.size(0)
        total_correct += int((logits.detach().argmax(1) == joint_y).sum().item())
        total_count += int(joint_y.size(0))

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)
