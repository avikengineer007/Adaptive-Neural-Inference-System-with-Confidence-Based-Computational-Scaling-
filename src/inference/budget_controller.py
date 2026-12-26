from typing import Dict, List, Optional, Tuple
import torch

from src.inference.policies import evaluate_exit_policy


def compute_average_cost(exit_distribution: List[float], exit_costs: List[float]) -> float:
    """Compute expected compute cost (FLOPs or latency) given exit distribution."""
    return sum(p * c for p, c in zip(exit_distribution, exit_costs))


def find_threshold_for_budget(
    exit_logits_list: List[torch.Tensor],
    labels: torch.Tensor,
    exit_costs: List[float],
    target_cost: float,
    criterion: str = "max_softmax",
    temperatures: Optional[List[float]] = None,
    patience: int = 1,
    num_steps: int = 25,
) -> Tuple[List[float], Dict[str, object]]:
    """Binary search on validation set for a uniform threshold meeting target_cost.

    Higher threshold -> fewer early exits -> higher average cost.
    """
    num_exits = len(exit_logits_list)
    low, high = 0.0, 1.0
    best_thresholds = [1.0] * (num_exits - 1)
    best_res = evaluate_exit_policy(
        exit_logits_list, labels, criterion=criterion,
        thresholds=best_thresholds, temperatures=temperatures, patience=patience,
    )

    for _ in range(num_steps):
        mid = 0.5 * (low + high)
        thresholds = [mid] * (num_exits - 1)
        res = evaluate_exit_policy(
            exit_logits_list, labels, criterion=criterion,
            thresholds=thresholds, temperatures=temperatures, patience=patience,
        )
        avg_cost = compute_average_cost(res["exit_distribution"], exit_costs)
        if avg_cost <= target_cost:
            best_thresholds = thresholds
            best_res = res
            low = mid  # Try higher threshold for better accuracy within budget
        else:
            high = mid

    best_res["avg_cost"] = compute_average_cost(best_res["exit_distribution"], exit_costs)
    return best_thresholds, best_res


class BudgetController:
    """Runtime proportional controller that adjusts exit thresholds to meet a target cost."""

    def __init__(
        self,
        initial_thresholds: List[float],
        target_cost: float,
        kp: float = 0.05,
        min_thresh: float = 0.05,
        max_thresh: float = 0.99,
    ) -> None:
        self.thresholds = list(initial_thresholds)
        self.target_cost = target_cost
        self.kp = kp
        self.min_thresh = min_thresh
        self.max_thresh = max_thresh

    def step(self, observed_cost: float) -> List[float]:
        """Adjust thresholds based on observed cost vs target_cost."""
        error = (observed_cost - self.target_cost) / max(self.target_cost, 1e-6)
        # If observed_cost > target_cost, lower threshold to exit earlier
        delta = -self.kp * error
        self.thresholds = [
            min(self.max_thresh, max(self.min_thresh, t + delta))
            for t in self.thresholds
        ]
        return list(self.thresholds)
