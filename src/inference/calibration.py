from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 50) -> float:
    """Fit a scalar temperature T > 0 on validation logits by minimizing NLL."""
    logits = logits.detach().float()
    labels = labels.detach().long()
    log_temp = nn.Parameter(torch.zeros(1, device=logits.device))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)
    criterion = nn.CrossEntropyLoss()

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=1e-2, max=100.0)
        loss = criterion(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(min=1e-2, max=100.0).item())


def fit_exit_temperatures(
    exit_logits_list: List[torch.Tensor],
    labels: torch.Tensor,
) -> List[float]:
    """Fit temperature scaling independently for each exit head on validation data."""
    return [fit_temperature(logits, labels) for logits in exit_logits_list]


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by temperature."""
    return logits / max(temperature, 1e-6)


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) given predicted probabilities."""
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels).float()
    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    ece = torch.zeros(1, device=probs.device)

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            acc_in_bin = accuracies[in_bin].mean()
            avg_conf_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
    return float(ece.item())
