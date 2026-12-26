import torch
from src.models.early_exit import build_early_exit_resnet
from src.evaluation.benchmark import (
    estimate_exit_flops,
    measure_latency,
    random_exit_baseline,
)
from src.evaluation.robustness import (
    add_gaussian_noise,
    adjust_brightness,
    gaussian_blur_batch,
    generate_ood_noise,
)


def test_measure_latency_cpu():
    model = build_early_exit_resnet("resnet14", num_classes=100)
    res = measure_latency(model, (1, 3, 32, 32), torch.device("cpu"), warmup=2, runs=5)
    assert res["mean_ms"] > 0.0
    assert res["p95_ms"] >= res["mean_ms"]


def test_estimate_exit_flops():
    flops = estimate_exit_flops("resnet32")
    assert len(flops) == 4
    assert flops[-1] == 1.0
    assert all(flops[i] < flops[i + 1] for i in range(3))


def test_random_exit_baseline():
    logits_list = [torch.randn(20, 10) for _ in range(4)]
    labels = torch.randint(0, 10, (20,))
    acc = random_exit_baseline(logits_list, labels, [0.25, 0.25, 0.25, 0.25])
    assert 0.0 <= acc <= 100.0


def test_robustness_corruptions():
    x = torch.randn(4, 3, 32, 32)
    assert add_gaussian_noise(x, 0.1).shape == x.shape
    assert adjust_brightness(x, 0.5).shape == x.shape
    assert gaussian_blur_batch(x, 3).shape == x.shape
    assert generate_ood_noise(x.shape, x.device).shape == x.shape
