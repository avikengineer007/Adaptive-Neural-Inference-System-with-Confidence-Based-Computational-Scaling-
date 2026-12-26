import pytest
import torch
from src.inference.calibration import fit_exit_temperatures, compute_ece
from src.inference.policies import compute_confidence, evaluate_exit_policy


def test_temperature_scaling_and_ece():
    torch.manual_seed(0)
    logits = [torch.randn(100, 10) * 3.0 for _ in range(4)]
    labels = torch.randint(0, 10, (100,))
    temps = fit_exit_temperatures(logits, labels)
    assert len(temps) == 4
    assert all(t > 0.0 for t in temps)

    probs = torch.softmax(logits[0], dim=1)
    ece = compute_ece(probs, labels)
    assert 0.0 <= ece <= 1.0


@pytest.mark.parametrize("criterion", ["max_softmax", "entropy", "margin"])
def test_confidence_criteria_range(criterion: str):
    logits = torch.randn(16, 100)
    conf = compute_confidence(logits, criterion=criterion)
    assert conf.shape == (16,)
    assert torch.all(conf >= 0.0) and torch.all(conf <= 1.0 + 1e-5)


def test_evaluate_exit_policy_patience():
    torch.manual_seed(1)
    n, c = 32, 10
    labels = torch.zeros(n, dtype=torch.long)
    # Make all exits strongly predict class 0
    logits_list = []
    for _ in range(4):
        l = torch.zeros(n, c)
        l[:, 0] = 10.0
        logits_list.append(l)

    res_p1 = evaluate_exit_policy(logits_list, labels, thresholds=[0.5, 0.5, 0.5], patience=1)
    assert res_p1["exit_distribution"][0] == 1.0
    assert res_p1["accuracy"] == 100.0

    res_p2 = evaluate_exit_policy(logits_list, labels, thresholds=[0.5, 0.5, 0.5], patience=2)
    assert res_p2["exit_distribution"][1] == 1.0
    assert res_p2["accuracy"] == 100.0
