import torch
from src.inference.budget_controller import (
    BudgetController,
    compute_average_cost,
    find_threshold_for_budget,
)


def test_find_threshold_for_budget():
    torch.manual_seed(0)
    n, c = 64, 10
    labels = torch.randint(0, c, (n,))
    logits_list = [torch.randn(n, c) * (i + 1) for i in range(4)]
    exit_costs = [0.25, 0.50, 0.75, 1.00]

    thresholds, res = find_threshold_for_budget(
        logits_list, labels, exit_costs=exit_costs, target_cost=0.60, criterion="max_softmax"
    )
    assert len(thresholds) == 3
    assert res["avg_cost"] <= 0.65  # Meets or closely approaches budget


def test_budget_controller_step():
    ctrl = BudgetController([0.8, 0.8, 0.8], target_cost=0.5, kp=0.1)
    # Observed cost too high -> thresholds should decrease
    new_t = ctrl.step(observed_cost=0.75)
    assert all(t < 0.8 for t in new_t)
    # Observed cost too low -> thresholds should increase
    new_t2 = ctrl.step(observed_cost=0.25)
    assert all(t2 > t1 for t1, t2 in zip(new_t, new_t2))
