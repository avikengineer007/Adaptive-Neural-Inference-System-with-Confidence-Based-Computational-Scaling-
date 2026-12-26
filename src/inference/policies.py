import math
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F

from src.inference.calibration import apply_temperature, compute_ece


def compute_confidence(logits: torch.Tensor, criterion: str = "max_softmax") -> torch.Tensor:
    """Compute per-sample confidence score in [0, 1] (higher = more confident)."""
    probs = F.softmax(logits, dim=1)
    if criterion == "max_softmax":
        return probs.max(dim=1).values
    if criterion == "entropy":
        num_classes = probs.size(1)
        ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=1)
        return 1.0 - ent / math.log(num_classes)
    if criterion == "margin":
        top2 = torch.topk(probs, k=2, dim=1).values
        return top2[:, 0] - top2[:, 1]
    raise ValueError(f"Unknown exit criterion: {criterion}")


@torch.no_grad()
def evaluate_exit_policy(
    exit_logits_list: List[torch.Tensor],
    labels: torch.Tensor,
    criterion: str = "max_softmax",
    thresholds: Optional[List[float]] = None,
    temperatures: Optional[List[float]] = None,
    patience: int = 1,
) -> Dict[str, object]:
    """Simulate early-exit inference on precomputed exit logits.

    Args:
        exit_logits_list: List of [N, C] tensors, one per exit head.
        labels: Ground-truth [N] tensor.
        criterion: 'max_softmax', 'entropy', or 'margin'.
        thresholds: Confidence thresholds for intermediate exits (len = num_exits - 1).
        temperatures: Optional temperature per exit head.
        patience: Number of consecutive exits that must agree on top-1 prediction
            before exiting (1 = standard confidence thresholding).
    """
    num_exits = len(exit_logits_list)
    n_samples = labels.size(0)
    if thresholds is None:
        thresholds = [0.8] * (num_exits - 1)
    if len(thresholds) != num_exits - 1:
        raise ValueError(f"Expected {num_exits - 1} thresholds, got {len(thresholds)}")

    scaled_logits = []
    for i, logits in enumerate(exit_logits_list):
        t = temperatures[i] if temperatures is not None else 1.0
        scaled_logits.append(apply_temperature(logits, t))

    exited = torch.zeros(n_samples, dtype=torch.bool, device=labels.device)
    exit_indices = torch.full((n_samples,), num_exits - 1, dtype=torch.long, device=labels.device)
    final_probs = F.softmax(scaled_logits[-1], dim=1).clone()

    prev_preds = None
    agree_streak = torch.zeros(n_samples, dtype=torch.long, device=labels.device)

    for i in range(num_exits):
        probs_i = F.softmax(scaled_logits[i], dim=1)
        preds_i = probs_i.argmax(dim=1)
        if prev_preds is None:
            agree_streak = torch.ones(n_samples, dtype=torch.long, device=labels.device)
        else:
            agree_streak = torch.where(preds_i == prev_preds, agree_streak + 1, torch.ones_like(agree_streak))
        prev_preds = preds_i

        if i < num_exits - 1:
            conf_i = compute_confidence(scaled_logits[i], criterion=criterion)
            can_exit = (~exited) & (conf_i >= thresholds[i]) & (agree_streak >= patience)
            if can_exit.any():
                final_probs[can_exit] = probs_i[can_exit]
                exit_indices[can_exit] = i
                exited = exited | can_exit

    final_preds = final_probs.argmax(dim=1)
    accuracy = 100.0 * float((final_preds == labels).float().mean().item())
    ece = compute_ece(final_probs, labels)
    exit_dist = [float((exit_indices == i).float().mean().item()) for i in range(num_exits)]

    return {
        "accuracy": accuracy,
        "ece": ece,
        "exit_distribution": exit_dist,
        "exit_indices": exit_indices,
        "final_probs": final_probs,
    }
