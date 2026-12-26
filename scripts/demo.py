import argparse
import torch
from src.models.early_exit import build_early_exit_resnet
from src.inference.policies import compute_confidence
from src.evaluation.benchmark import estimate_exit_flops


@torch.no_grad()
def run_demo(arch: str = "resnet32", num_samples: int = 8, threshold: float = 0.6) -> None:
    """Demonstrate per-input exit point, confidence, and compute saved."""
    model = build_early_exit_resnet(arch=arch, num_classes=100).eval()
    exit_flops = estimate_exit_flops(arch=arch)
    x = torch.randn(num_samples, 3, 32, 32)
    logits_list = model(x)

    print(f"Demo ({arch}, threshold={threshold:.2f}, max_softmax):")
    print(f"{'Sample':>6} | {'Exit':>4} | {'Pred':>4} | {'Confidence':>10} | {'Compute Saved':>13}")
    print("-" * 50)
    for idx in range(num_samples):
        chosen_exit = len(logits_list) - 1
        chosen_conf = 0.0
        chosen_pred = -1
        for e, logits in enumerate(logits_list):
            conf = float(compute_confidence(logits[idx : idx + 1], "max_softmax").item())
            pred = int(logits[idx].argmax().item())
            if e < len(logits_list) - 1 and conf >= threshold:
                chosen_exit, chosen_conf, chosen_pred = e, conf, pred
                break
            chosen_exit, chosen_conf, chosen_pred = e, conf, pred
        saved_pct = (1.0 - exit_flops[chosen_exit]) * 100.0
        print(f"{idx:>6} | E{chosen_exit:>3} | {chosen_pred:>4} | {chosen_conf:>10.4f} | {saved_pct:>12.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Early-Exit Inference Demo")
    parser.add_argument("--arch", type=str, default="resnet32")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()
    run_demo(args.arch, args.num_samples, args.threshold)
