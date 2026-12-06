from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DreamReference:
    class_ids: torch.Tensor                 # [C] on CPU
    means: torch.Tensor                     # [C, D] on CPU
    variances: torch.Tensor                 # [C, D] on CPU
    normalized_features: Dict[int, torch.Tensor]  # class -> [Nc, D] CPU
    class_counts: Dict[int, int]            # class -> number of buffer references


@dataclass
class RemStats:
    steps: int
    mean_loss: float
    mean_accuracy: float
    mean_selected_confidence: float
    mean_selected_relative_si: float
    mean_selected_nn_distance: float
    valid_candidate_fraction: float
    fallback_fraction: float
    mean_candidates_per_source: float
    reference_classes: int
    reference_min_samples_per_class: float = float("nan")
    reference_mean_samples_per_class: float = float("nan")
    reference_max_samples_per_class: float = float("nan")
    reference_build_time_sec: float = 0.0
    candidate_generation_time_sec: float = 0.0
    candidate_scoring_selection_time_sec: float = 0.0
    dream_update_time_sec: float = 0.0


def _sync_if_profile(device, enabled: bool):
    if bool(enabled) and torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _profile_start(device, enabled: bool):
    if not bool(enabled):
        return None
    _sync_if_profile(device, True)
    return time.perf_counter()


def _profile_stop(start, device, enabled: bool):
    if start is None or not bool(enabled):
        return 0.0
    _sync_if_profile(device, True)
    return float(time.perf_counter() - start)


def _freeze_batchnorm_running_stats(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def _transform_batch(examples: torch.Tensor, transform) -> torch.Tensor:
    if transform is None:
        return examples.clone()
    return torch.stack([transform(x) for x in examples], dim=0)


def class_balanced_probabilities(buffer, allowed_classes: Optional[Sequence[int]] = None) -> torch.Tensor:
    """Equal total probability mass per present class.

    If allowed_classes is given, all other examples receive zero probability.
    This is used by REM so dreaming focuses only on OLD classes, while NREM
    still balances all currently seen classes.
    """
    if buffer.is_empty():
        raise RuntimeError("Cannot build sampling probabilities for an empty buffer.")

    labels = buffer.labels[: len(buffer)].detach().cpu().long()
    if allowed_classes is None:
        class_ids = torch.unique(labels, sorted=True).tolist()
    else:
        allowed = {int(c) for c in allowed_classes}
        class_ids = [int(c) for c in torch.unique(labels, sorted=True).tolist() if int(c) in allowed]

    probabilities = torch.zeros(len(buffer), dtype=torch.float64)
    if not class_ids:
        return probabilities

    class_mass = 1.0 / float(len(class_ids))
    for class_id in class_ids:
        idx = torch.nonzero(labels == int(class_id), as_tuple=False).flatten()
        if idx.numel() > 0:
            probabilities[idx] = class_mass / float(idx.numel())
    s = probabilities.sum()
    if float(s) > 0.0:
        probabilities /= s
    return probabilities


@torch.no_grad()
def build_dream_reference(
    model,
    buffer,
    device,
    eval_transform,
    allowed_classes: Sequence[int],
    batch_size: int = 128,
    gaussian_shrinkage: float = 0.10,
    var_floor_ratio: float = 0.01,
) -> Optional[DreamReference]:
    """Fit a lightweight class-conditional diagonal Gaussian in CURRENT feature space.

    Important design choice for REM:
    We intentionally fit this reference immediately before REM from deterministic
    buffer features. This avoids comparing current features with stale coordinates
    from an older backbone. The reference is not meant to reconstruct the complete
    historical distribution; it only provides a local density model that lets REM
    choose augmented views with controlled novelty.
    """
    if buffer.is_empty():
        return None
    if not 0.0 <= float(gaussian_shrinkage) <= 1.0:
        raise ValueError("gaussian_shrinkage must be in [0, 1].")
    if float(var_floor_ratio) < 0.0:
        raise ValueError("var_floor_ratio must be non-negative.")

    allowed = {int(c) for c in allowed_classes}
    labels_all = buffer.labels[: len(buffer)].detach().cpu().long()
    keep = torch.tensor([int(y) in allowed for y in labels_all.tolist()], dtype=torch.bool)
    indices = torch.nonzero(keep, as_tuple=False).flatten()
    if indices.numel() == 0:
        return None

    was_training = model.training
    model.eval()
    feats = []
    ys = []
    for start in range(0, int(indices.numel()), int(batch_size)):
        idx = indices[start : start + int(batch_size)]
        raw = buffer.examples[idx]
        x = _transform_batch(raw, eval_transform).to(device)
        y = buffer.labels[idx].detach().cpu().long()
        _, feature_dict = model(x, return_features=True)
        feats.append(feature_dict["penultimate"].detach().cpu())
        ys.append(y)
    if was_training:
        model.train()

    features = torch.cat(feats, dim=0).float()
    labels = torch.cat(ys, dim=0).long()
    global_var = features.var(dim=0, unbiased=False)
    global_scale = float(global_var.mean().item())
    absolute_floor = max(1e-8, float(var_floor_ratio) * max(global_scale, 1e-8))

    class_ids = []
    means = []
    variances = []
    normalized_features: Dict[int, torch.Tensor] = {}
    class_counts: Dict[int, int] = {}

    for class_id in sorted(set(labels.tolist())):
        class_mask = labels == int(class_id)
        class_features = features[class_mask]
        if class_features.size(0) < 1:
            continue

        mean = class_features.mean(dim=0)
        if class_features.size(0) >= 2:
            class_var = class_features.var(dim=0, unbiased=False)
        else:
            class_var = global_var.clone()
        variance = (
            (1.0 - float(gaussian_shrinkage)) * class_var
            + float(gaussian_shrinkage) * global_var
        ).clamp_min(absolute_floor)

        class_ids.append(int(class_id))
        means.append(mean)
        variances.append(variance)
        normalized_features[int(class_id)] = F.normalize(class_features, dim=1)
        class_counts[int(class_id)] = int(class_features.size(0))

    if not class_ids:
        return None

    return DreamReference(
        class_ids=torch.tensor(class_ids, dtype=torch.long),
        means=torch.stack(means, dim=0),
        variances=torch.stack(variances, dim=0),
        normalized_features=normalized_features,
        class_counts=class_counts,
    )


def _lookup_reference(reference: DreamReference):
    return {int(c): idx for idx, c in enumerate(reference.class_ids.tolist())}


def _relative_gaussian_self_information(
    features: torch.Tensor,
    labels: torch.Tensor,
    reference: DreamReference,
) -> torch.Tensor:
    """Gaussian self-information up to the class-dependent additive constant.

    For z|c ~ N(mu_c, diag(sigma_c^2)),
        -log p(z|c) = const_c + 1/2 * sum_j (z_j-mu_j)^2/sigma_j^2.

    REM selection is performed within each source/class, so const_c does not
    affect ranking. We normalize by feature dimension for stable magnitudes.
    """
    lookup = _lookup_reference(reference)
    out = torch.empty(features.size(0), device=features.device, dtype=features.dtype)
    d = max(int(features.size(1)), 1)
    for class_id in torch.unique(labels).tolist():
        class_id = int(class_id)
        if class_id not in lookup:
            raise KeyError(f"Class {class_id} is missing from dream reference.")
        mask = labels == class_id
        ref_idx = lookup[class_id]
        mean = reference.means[ref_idx].to(features.device, features.dtype)
        var = reference.variances[ref_idx].to(features.device, features.dtype)
        standardized = (features[mask] - mean).pow(2) / var
        out[mask] = 0.5 * standardized.sum(dim=1) / float(d)
    return out


def _nearest_buffer_cosine_distance(
    selected_features: torch.Tensor,
    selected_labels: torch.Tensor,
    reference: DreamReference,
) -> torch.Tensor:
    selected = F.normalize(selected_features, dim=1)
    distances = torch.empty(selected.size(0), device=selected.device, dtype=selected.dtype)
    for class_id in torch.unique(selected_labels).tolist():
        class_id = int(class_id)
        mask = selected_labels == class_id
        refs = reference.normalized_features[class_id].to(selected.device, selected.dtype)
        similarities = selected[mask] @ refs.t()
        distances[mask] = 1.0 - similarities.max(dim=1).values
    return distances


def _sample_raw_sources(
    buffer,
    probabilities: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
):
    if float(probabilities.sum()) <= 0.0:
        return None, None
    indices = torch.multinomial(
        probabilities,
        num_samples=int(batch_size),
        replacement=True,
        generator=generator,
    )
    return buffer.examples[indices].clone(), buffer.labels[indices].clone().long()


def _build_candidates(raw_sources: torch.Tensor, dream_transform, candidates_per_source: int):
    candidates = []
    source_ids = []
    for source_idx in range(raw_sources.size(0)):
        for _ in range(int(candidates_per_source)):
            candidates.append(dream_transform(raw_sources[source_idx]))
            source_ids.append(source_idx)
    return torch.stack(candidates, dim=0), torch.tensor(source_ids, dtype=torch.long)


def _select_candidate_indices(
    *,
    mode: str,
    candidate_scores: torch.Tensor,
    candidate_distances: torch.Tensor,
    candidate_probs: torch.Tensor,
    candidate_predictions: torch.Tensor,
    candidate_labels: torch.Tensor,
    source_ids: torch.Tensor,
    generator: torch.Generator,
):
    """Select exactly one dream per source for update-matched REM controls.

    Semantic guard: prefer candidates the current model still classifies as the
    source label. If none are correct, fall back to the candidate with maximum
    correct-class probability. The fallback avoids variable batch sizes while
    logging how often the strong augmentation exceeded current invariance.
    """
    if mode not in {"rem_random", "rem_confidence", "rem_farthest", "rem_si_low", "rem_si_mid", "rem_si_high"}:
        raise ValueError(f"Unknown REM selection mode: {mode}")
    selected = []
    fallback_count = 0
    valid_count = 0
    total_candidates = int(candidate_scores.numel())

    for source_idx in torch.unique(source_ids, sorted=True).tolist():
        idx = torch.nonzero(source_ids == int(source_idx), as_tuple=False).flatten()
        labels = candidate_labels[idx]
        preds = candidate_predictions[idx]
        valid_mask = preds == labels
        valid_idx = idx[valid_mask]
        valid_count += int(valid_idx.numel())

        if valid_idx.numel() == 0:
            fallback_count += 1
            y = int(candidate_labels[idx[0]].item())
            p_y = candidate_probs[idx, y]
            chosen = idx[p_y.argmax()]
            selected.append(chosen)
            continue

        if mode == "rem_random":
            pos = torch.randint(
                0,
                int(valid_idx.numel()),
                (1,),
                generator=generator,
            ).item()
            selected.append(valid_idx[int(pos)])
            continue

        y = int(candidate_labels[valid_idx[0]].item())
        if mode == "rem_confidence":
            # Ablation A: use exactly the same candidates and semantic guard as
            # High-SI, but choose the easiest/highest-confidence valid dream.
            # If High-SI still wins, its benefit cannot be explained merely by
            # filtering out augmentation views that the current model distrusts.
            p_y = candidate_probs[valid_idx, y]
            selected.append(valid_idx[p_y.argmax()])
            continue

        if mode == "rem_farthest":
            # Ablation C: geometry-only novelty. Use the exact same candidate
            # set and semantic guard as High-SI, but ignore the Gaussian density
            # model and choose the valid dream farthest from its nearest same-
            # class buffer feature in cosine distance. This tests whether SI adds
            # value beyond simply selecting a geometrically distant candidate.
            distances = candidate_distances[valid_idx]
            selected.append(valid_idx[distances.argmax()])
            continue

        scores = candidate_scores[valid_idx]
        order = torch.argsort(scores, descending=False)
        n_valid = int(valid_idx.numel())

        # Ablation B: explicit low / mid / high self-information bands.
        # We choose the rank closest to each band's midpoint. This is deterministic
        # and update matched. Using a midpoint rather than the band's upper edge
        # avoids making the three conditions merely 'increasing maxima'.
        band_map = {
            "rem_si_low": (0.00, 0.30),
            "rem_si_mid": (0.40, 0.70),
            "rem_si_high": (0.80, 1.00),
        }
        band_lo, band_hi = band_map[mode]
        target_q = 0.5 * (band_lo + band_hi)
        if n_valid <= 1:
            chosen_rank = 0
        else:
            empirical_q = torch.arange(n_valid, dtype=torch.float32) / float(n_valid - 1)
            in_band = (empirical_q >= band_lo) & (empirical_q <= band_hi)
            candidate_ranks = torch.nonzero(in_band, as_tuple=False).flatten()
            if candidate_ranks.numel() == 0:
                chosen_rank = int(torch.argmin((empirical_q - target_q).abs()).item())
            else:
                local = torch.argmin((empirical_q[candidate_ranks] - target_q).abs())
                chosen_rank = int(candidate_ranks[int(local.item())].item())
        selected.append(valid_idx[order[chosen_rank]])

    return (
        torch.stack(selected).long(),
        valid_count / max(total_candidates, 1),
        fallback_count / max(int(torch.unique(source_ids).numel()), 1),
    )


def run_extra_replay(
    *,
    model,
    buffer,
    device,
    replay_transform,
    old_classes: Sequence[int],
    base_lr: float,
    batch_size: int,
    passes: float,
    lr_ratio: float,
    freeze_bn: bool,
    seed: int,
    grad_clip_norm: float = 0.0,
) -> RemStats:
    """Compute-matched control: extra ordinary replay on OLD classes only."""
    if buffer.is_empty() or float(passes) <= 0.0 or len(old_classes) == 0:
        return RemStats(0, 0.0, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0)

    probabilities = class_balanced_probabilities(buffer, allowed_classes=old_classes)
    if float(probabilities.sum()) <= 0.0:
        return RemStats(0, 0.0, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0)

    steps = max(1, int(math.ceil(float(passes) * int((probabilities > 0).sum()) / int(batch_size))))
    optimizer = torch.optim.SGD(model.parameters(), lr=float(base_lr) * float(lr_ratio), momentum=0.0, weight_decay=0.0)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 3119)

    model.train()
    if freeze_bn:
        _freeze_batchnorm_running_stats(model)

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for _ in range(steps):
        raw, y_cpu = _sample_raw_sources(buffer, probabilities, batch_size, generator)
        x = _transform_batch(raw, replay_transform).to(device)
        y = y_cpu.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Extra replay produced non-finite logits before optimizer step")
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Extra replay loss became non-finite")
        loss.backward()
        if float(grad_clip_norm) > 0.0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                raise FloatingPointError(f"Extra replay gradient norm became non-finite: {grad_norm}")
        optimizer.step()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and not torch.isfinite(parameter).all():
                raise FloatingPointError(f"Extra replay optimizer produced non-finite parameter: {name}")

        bsz = int(y.size(0))
        total_loss += float(loss.item()) * bsz
        total_correct += int((logits.detach().argmax(1) == y).sum().item())
        total_count += bsz

    return RemStats(
        steps=steps,
        mean_loss=total_loss / max(total_count, 1),
        mean_accuracy=total_correct / max(total_count, 1),
        mean_selected_confidence=float("nan"),
        mean_selected_relative_si=float("nan"),
        mean_selected_nn_distance=float("nan"),
        valid_candidate_fraction=float("nan"),
        fallback_fraction=0.0,
        mean_candidates_per_source=1.0,
        reference_classes=0,
    )


def run_rem_dreaming(
    *,
    model,
    buffer,
    device,
    eval_transform,
    dream_transform,
    old_classes: Sequence[int],
    base_lr: float,
    batch_size: int,
    passes: float,
    lr_ratio: float,
    freeze_bn: bool,
    candidates_per_source: int,
    gaussian_shrinkage: float,
    var_floor_ratio: float,
    reference_batch_size: int,
    mode: str,
    seed: int,
    profile_timing: bool = False,
    grad_clip_norm: float = 0.0,
) -> RemStats:
    """REM: class-balanced OLD-memory dreaming with optional SI control.

    rem_random:     identical candidate generation and semantic guard, random valid dream.
    rem_confidence: Ablation A; highest correct-class confidence valid dream.
    rem_farthest:   Ablation C; farthest valid dream by nearest-buffer cosine distance.
    rem_si_low/mid/high: Ablation B; explicit SI novelty bands.
    """
    if mode not in {"rem_random", "rem_confidence", "rem_farthest", "rem_si_low", "rem_si_mid", "rem_si_high"}:
        raise ValueError(f"Unsupported REM mode: {mode}")
    if buffer.is_empty() or float(passes) <= 0.0 or len(old_classes) == 0:
        return RemStats(0, 0.0, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0)
    if int(candidates_per_source) < 2:
        raise ValueError("candidates_per_source must be at least 2 for REM selection.")

    probabilities = class_balanced_probabilities(buffer, allowed_classes=old_classes)
    active_examples = int((probabilities > 0).sum().item())
    if active_examples == 0:
        return RemStats(0, 0.0, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0)

    _reference_start = _profile_start(device, profile_timing)
    reference = build_dream_reference(
        model=model,
        buffer=buffer,
        device=device,
        eval_transform=eval_transform,
        allowed_classes=old_classes,
        batch_size=reference_batch_size,
        gaussian_shrinkage=gaussian_shrinkage,
        var_floor_ratio=var_floor_ratio,
    )
    reference_build_time_sec = _profile_stop(_reference_start, device, profile_timing)
    if reference is None:
        return RemStats(0, 0.0, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0)

    steps = max(1, int(math.ceil(float(passes) * active_examples / int(batch_size))))
    optimizer = torch.optim.SGD(model.parameters(), lr=float(base_lr) * float(lr_ratio), momentum=0.0, weight_decay=0.0)
    sample_generator = torch.Generator(device="cpu")
    sample_generator.manual_seed(int(seed) + 4001)
    selection_generator = torch.Generator(device="cpu")
    selection_generator.manual_seed(int(seed) + 5003)

    # torchvision stochastic transforms use the global CPU torch RNG. Candidate
    # generation below runs inside torch.random.fork_rng so REM does NOT perturb
    # the random stream used by later Wake tasks. all selection modes also receive
    # the same candidate seed at the same task/step.

    model.train()
    if freeze_bn:
        _freeze_batchnorm_running_stats(model)

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    total_confidence = 0.0
    total_si = 0.0
    total_nn_distance = 0.0
    total_valid_fraction = 0.0
    total_fallback_fraction = 0.0
    candidate_generation_time_sec = 0.0
    candidate_scoring_selection_time_sec = 0.0
    dream_update_time_sec = 0.0

    for step_idx in range(steps):
        raw_sources, y_cpu = _sample_raw_sources(buffer, probabilities, batch_size, sample_generator)
        _generation_start = _profile_start(device, profile_timing)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + 6007 + int(step_idx))
            candidates_cpu, source_ids = _build_candidates(raw_sources, dream_transform, candidates_per_source)
        candidate_generation_time_sec += _profile_stop(_generation_start, device, profile_timing)
        candidate_labels_cpu = y_cpu[source_ids]

        _scoring_start = _profile_start(device, profile_timing)
        candidates = candidates_cpu.to(device)
        candidate_labels = candidate_labels_cpu.to(device)
        with torch.no_grad():
            logits, feature_dict = model(candidates, return_features=True)
            features = feature_dict["penultimate"]
            probs = F.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1)
            relative_si = _relative_gaussian_self_information(features, candidate_labels, reference)
            candidate_nn_distance = _nearest_buffer_cosine_distance(
                features,
                candidate_labels,
                reference,
            )

            selected_idx, valid_fraction, fallback_fraction = _select_candidate_indices(
                mode=mode,
                candidate_scores=relative_si.detach().cpu(),
                candidate_distances=candidate_nn_distance.detach().cpu(),
                candidate_probs=probs.detach().cpu(),
                candidate_predictions=predictions.detach().cpu(),
                candidate_labels=candidate_labels.detach().cpu(),
                source_ids=source_ids,
                generator=selection_generator,
            )
            selected_idx_device = selected_idx.to(device)
            selected_labels = candidate_labels[selected_idx_device]
            nn_distance = candidate_nn_distance[selected_idx_device]
            selected_conf = probs[selected_idx_device, selected_labels]
            selected_si = relative_si[selected_idx_device]
        candidate_scoring_selection_time_sec += _profile_stop(_scoring_start, device, profile_timing)

        x_dream = candidates[selected_idx_device]
        y_dream = candidate_labels[selected_idx_device]

        _update_start = _profile_start(device, profile_timing)
        optimizer.zero_grad(set_to_none=True)
        dream_logits = model(x_dream)
        if not torch.isfinite(dream_logits).all():
            raise FloatingPointError("REM produced non-finite logits before optimizer step")
        loss = F.cross_entropy(dream_logits, y_dream)
        if not torch.isfinite(loss):
            raise FloatingPointError("REM loss became non-finite")
        loss.backward()
        if float(grad_clip_norm) > 0.0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                raise FloatingPointError(f"REM gradient norm became non-finite: {grad_norm}")
        optimizer.step()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and not torch.isfinite(parameter).all():
                raise FloatingPointError(f"REM optimizer produced non-finite parameter: {name}")
        dream_update_time_sec += _profile_stop(_update_start, device, profile_timing)

        bsz = int(y_dream.size(0))
        total_loss += float(loss.item()) * bsz
        total_correct += int((dream_logits.detach().argmax(1) == y_dream).sum().item())
        total_count += bsz
        total_confidence += float(selected_conf.mean().item())
        total_si += float(selected_si.mean().item())
        total_nn_distance += float(nn_distance.mean().item())
        total_valid_fraction += float(valid_fraction)
        total_fallback_fraction += float(fallback_fraction)

    reference_counts = list(reference.class_counts.values())
    return RemStats(
        steps=steps,
        mean_loss=total_loss / max(total_count, 1),
        mean_accuracy=total_correct / max(total_count, 1),
        mean_selected_confidence=total_confidence / max(steps, 1),
        mean_selected_relative_si=total_si / max(steps, 1),
        mean_selected_nn_distance=total_nn_distance / max(steps, 1),
        valid_candidate_fraction=total_valid_fraction / max(steps, 1),
        fallback_fraction=total_fallback_fraction / max(steps, 1),
        mean_candidates_per_source=float(candidates_per_source),
        reference_classes=int(reference.class_ids.numel()),
        reference_min_samples_per_class=float(min(reference_counts)) if reference_counts else float("nan"),
        reference_mean_samples_per_class=(
            float(sum(reference_counts)) / float(len(reference_counts))
            if reference_counts else float("nan")
        ),
        reference_max_samples_per_class=float(max(reference_counts)) if reference_counts else float("nan"),
        reference_build_time_sec=float(reference_build_time_sec),
        candidate_generation_time_sec=float(candidate_generation_time_sec),
        candidate_scoring_selection_time_sec=float(candidate_scoring_selection_time_sec),
        dream_update_time_sec=float(dream_update_time_sec),
    )
