import argparse
import json
import os
import time
from typing import List
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR

from src.utils.seed import set_seed
from src.data.datasets import get_dataloaders
from src.models.early_exit import build_early_exit_resnet


def compute_early_exit_loss(
    logits_list: List[torch.Tensor],
    targets: torch.Tensor,
    strategy: str,
    exit_weights: List[float],
    distill_alpha: float = 0.5,
    distill_temp: float = 3.0,
) -> torch.Tensor:
    """Compute loss for joint, frozen, or self-distillation training."""
    ce = nn.CrossEntropyLoss()
    if strategy == "frozen":
        # Only train intermediate exits (0, 1, 2); final head is frozen
        return sum(
            w * ce(logits, targets)
            for w, logits in zip(exit_weights[:-1], logits_list[:-1])
        )

    total_ce = sum(w * ce(logits, targets) for w, logits in zip(exit_weights, logits_list))
    if strategy == "joint":
        return total_ce

    if strategy == "distill":
        teacher_logits = logits_list[-1].detach()
        teacher_probs = F.softmax(teacher_logits / distill_temp, dim=1)
        kl_loss = 0.0
        for logits in logits_list[:-1]:
            student_log_probs = F.log_softmax(logits / distill_temp, dim=1)
            kl_loss = kl_loss + F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
                distill_temp ** 2
            )
        kl_loss = kl_loss / (len(logits_list) - 1)
        return (1.0 - distill_alpha) * total_ce + distill_alpha * kl_loss

    raise ValueError(f"Unknown strategy: {strategy}")


@torch.no_grad()
def evaluate_all_exits(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> List[float]:
    """Return top-1 accuracy (%) for each exit head."""
    model.eval()
    correct = [0] * model.num_exits
    total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits_list = model(x)
        for i, logits in enumerate(logits_list):
            correct[i] += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return [100.0 * c / total for c in correct]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Early-Exit ResNet")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--strategy", type=str, choices=["joint", "frozen", "distill"], default="joint")
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--backbone-ckpt", type=str, default=None)
    parser.add_argument("--distill-alpha", type=float, default=0.5)
    parser.add_argument("--distill-temp", type=float, default=3.0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else cfg["seed"]
    arch = args.arch if args.arch is not None else cfg["model"]["arch"]
    epochs = args.epochs if args.epochs is not None else cfg["training"]["epochs"]
    exit_weights = [0.3, 0.5, 0.7, 1.0]

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_name=cfg["dataset"]["name"],
        data_dir=cfg["dataset"]["data_dir"],
        val_split=cfg["dataset"]["val_split"],
        batch_size=cfg["dataset"]["batch_size"],
        num_workers=cfg["dataset"]["num_workers"],
        seed=seed,
    )

    model = build_early_exit_resnet(
        arch=arch,
        num_classes=cfg["model"]["num_classes"],
        backbone_ckpt=args.backbone_ckpt,
    ).to(device)

    if args.strategy == "frozen":
        model.freeze_backbone()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(
        trainable_params,
        lr=cfg["training"]["lr"],
        momentum=cfg["training"]["momentum"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = MultiStepLR(
        optimizer,
        milestones=cfg["training"]["milestones"],
        gamma=cfg["training"]["gamma"],
    )
    use_amp = bool(cfg["training"].get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    ckpt_path = f"checkpoints/ee_{arch}_{args.strategy}_seed{seed}.pt"

    best_mean_val = 0.0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_list = model(x)
                loss = compute_early_exit_loss(
                    logits_list, y, args.strategy, exit_weights,
                    distill_alpha=args.distill_alpha, distill_temp=args.distill_temp,
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_accs = evaluate_all_exits(model, val_loader, device)
        mean_val = sum(val_accs) / len(val_accs)
        if mean_val > best_mean_val:
            best_mean_val = mean_val
            torch.save({"model": model.state_dict(), "val_accs": val_accs, "epoch": epoch}, ckpt_path)

        if epoch % 10 == 0 or epoch == epochs:
            accs_str = ", ".join(f"E{i}:{a:.1f}%" for i, a in enumerate(val_accs))
            print(f"Epoch {epoch:3d}/{epochs} | {accs_str}")

    elapsed = time.time() - t0
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test_accs = evaluate_all_exits(model, test_loader, device)

    metrics = {
        "arch": arch,
        "strategy": args.strategy,
        "seed": seed,
        "epochs": epochs,
        "val_accs": [round(a, 4) for a in ckpt["val_accs"]],
        "test_accs": [round(a, 4) for a in test_accs],
        "train_time_sec": round(elapsed, 2),
    }
    res_path = f"results/ee_{arch}_{args.strategy}_seed{seed}.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Done in {elapsed:.1f}s | Test Accs: {metrics['test_accs']} | Saved to {res_path}")


if __name__ == "__main__":
    main()
