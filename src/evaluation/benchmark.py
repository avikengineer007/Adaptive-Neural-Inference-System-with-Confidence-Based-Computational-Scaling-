import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int],
    device: torch.device,
    warmup: int = 10,
    runs: int = 50,
) -> Dict[str, float]:
    """Measure mean and p95 inference latency (ms) on CPU or GPU."""
    model.eval().to(device)
    x = torch.randn(*input_shape, device=device)

    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms: List[float] = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    return {
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def estimate_exit_flops(arch: str = "resnet32", num_classes: int = 100) -> List[float]:
    """Return cumulative relative FLOPs (normalized to full network = 1.0) per exit."""
    if arch == "resnet14":
        blocks = [2, 2, 2]
    elif arch == "resnet20":
        blocks = [3, 3, 3]
    elif arch == "resnet32":
        blocks = [5, 5, 5]
    elif arch == "resnet56":
        blocks = [9, 9, 9]
    else:
        raise ValueError(f"Unknown arch: {arch}")

    # Approximate MACs per stage for 32x32 input (each BasicBlock has 2 convs of 3x3)
    # Stage 1: 32x32, 16ch; Stage 2: 16x16, 32ch; Stage 3: 8x8, 64ch
    # Note: 32*32*16*16 == 16*16*32*32 == 8*8*64*64 (constant MACs per block across stages!)
    b1, b2, b3 = blocks
    mid_b3 = max(1, b3 // 2)
    head_cost = 0.01  # Lightweight AdaptiveAvgPool + Linear overhead

    c0 = b1 + head_cost
    c1 = b1 + b2 + head_cost
    c2 = b1 + b2 + mid_b3 + head_cost
    c3 = b1 + b2 + b3 + head_cost
    return [c0 / c3, c1 / c3, c2 / c3, 1.0]


@torch.no_grad()
def random_exit_baseline(
    exit_logits_list: List[torch.Tensor],
    labels: torch.Tensor,
    exit_distribution: List[float],
    seed: int = 42,
) -> float:
    """Evaluate accuracy when exiting randomly according to `exit_distribution`."""
    gen = torch.Generator(device=labels.device).manual_seed(seed)
    probs = torch.tensor(exit_distribution, dtype=torch.float, device=labels.device)
    probs = probs / probs.sum()
    chosen_exits = torch.multinomial(probs, num_samples=labels.size(0), replacement=True, generator=gen)

    correct = 0
    for i, logits in enumerate(exit_logits_list):
        mask = chosen_exits == i
        if mask.any():
            preds = logits[mask].argmax(dim=1)
            correct += (preds == labels[mask]).sum().item()
    return 100.0 * correct / labels.size(0)
