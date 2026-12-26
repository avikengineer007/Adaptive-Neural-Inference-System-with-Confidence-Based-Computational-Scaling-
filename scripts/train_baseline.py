import argparse
import json
import os
import time
import yaml
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR

from src.utils.seed import set_seed
from src.data.datasets import get_dataloaders
from src.models.resnet_cifar import build_resnet


@torch.no_grad()
def evaluate(model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> tuple[float, float]:
    """Evaluate top-1 accuracy (%) and average cross-entropy loss."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total, total_loss / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline ResNet backbone")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else cfg["seed"]
    arch = args.arch if args.arch is not None else cfg["model"]["arch"]
    epochs = args.epochs if args.epochs is not None else cfg["training"]["epochs"]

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

    model = build_resnet(arch, num_classes=cfg["model"]["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        model.parameters(),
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
    ckpt_path = f"checkpoints/baseline_{arch}_seed{seed}.pt"

    best_val_acc = 0.0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_acc, val_loss = evaluate(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model": model.state_dict(), "val_acc": val_acc, "epoch": epoch}, ckpt_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | val_acc={val_acc:.2f}% | val_loss={val_loss:.4f}")

    elapsed = time.time() - t0
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test_acc, test_loss = evaluate(model, test_loader, device)

    metrics = {
        "arch": arch,
        "seed": seed,
        "epochs": epochs,
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "train_time_sec": round(elapsed, 2),
    }
    res_path = f"results/baseline_{arch}_seed{seed}.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Done in {elapsed:.1f}s | Test Acc: {test_acc:.2f}% | Saved to {res_path}")


if __name__ == "__main__":
    main()
