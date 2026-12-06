import numpy as np
import torch


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    total_correct = 0
    total_count = 0

    for batch in data_loader:
        x = batch[0].to(device)
        y = batch[1].to(device)
        logits = model(x)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_count += int(y.size(0))

    return total_correct / max(total_count, 1)


def summarize_accuracy_matrix(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    num_tasks = matrix.shape[0]
    final_row = matrix[num_tasks - 1]
    valid_final = final_row[~np.isnan(final_row)]
    average_accuracy = float(np.mean(valid_final)) if valid_final.size else float("nan")

    forgetting_terms = []
    bwt_terms = []
    for task_id in range(num_tasks - 1):
        final_acc = matrix[num_tasks - 1, task_id]
        if np.isnan(final_acc):
            continue
        history = matrix[task_id : num_tasks, task_id]
        history = history[~np.isnan(history)]
        if history.size:
            forgetting_terms.append(float(np.max(history) - final_acc))
        diagonal = matrix[task_id, task_id]
        if not np.isnan(diagonal):
            bwt_terms.append(float(final_acc - diagonal))

    return {
        "average_accuracy": average_accuracy,
        "forgetting": float(np.mean(forgetting_terms)) if forgetting_terms else 0.0,
        "bwt": float(np.mean(bwt_terms)) if bwt_terms else 0.0,
    }
