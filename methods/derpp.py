import torch
import torch.nn.functional as F


def train_derpp_epoch(
    model,
    loader,
    buffer,
    optimizer,
    device,
    replay_batch_size,
    replay_transform,
    alpha=0.1,
    beta=0.5,
    update_buffer: bool = False,
):
    """Train one DER++ epoch, storing trajectory logits when insertion is enabled."""
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch in loader:
        if len(batch) < 3:
            raise RuntimeError("DER++ training requires (augmented_x, y, not_aug_x).")

        x_cpu, y_cpu, not_aug_cpu = batch[0], batch[1], batch[2]
        x = x_cpu.to(device)
        y = y_cpu.to(device)

        optimizer.zero_grad(set_to_none=True)

        current_logits = model(x)
        trajectory_logits = current_logits.detach()
        loss = F.cross_entropy(current_logits, y)

        if not buffer.is_empty():
            replay_x, _, old_logits = buffer.sample(
                replay_batch_size,
                device,
                transform=replay_transform,
                return_logits=True,
            )
            if old_logits is not None:
                replay_logits = model(replay_x)
                loss = loss + float(alpha) * F.mse_loss(replay_logits, old_logits)

            replay_x2, replay_y2 = buffer.sample(
                replay_batch_size,
                device,
                transform=replay_transform,
                return_logits=False,
            )
            replay_logits2 = model(replay_x2)
            loss = loss + float(beta) * F.cross_entropy(replay_logits2, replay_y2)

        loss.backward()
        optimizer.step()

        if update_buffer:
            buffer.add_data(
                examples=not_aug_cpu,
                labels=y_cpu,
                logits=trajectory_logits.cpu(),
            )

        total_loss += float(loss.item()) * y.size(0)
        total_correct += int((current_logits.detach().argmax(1) == y).sum().item())
        total_count += int(y.size(0))

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)
