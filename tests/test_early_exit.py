import pytest
import torch
from src.models.early_exit import build_early_exit_resnet
from scripts.train_early_exit import compute_early_exit_loss


def test_early_exit_forward_shapes():
    model = build_early_exit_resnet("resnet32", num_classes=100)
    x = torch.randn(4, 3, 32, 32)
    logits_list = model(x)
    assert len(logits_list) == 4
    for logits in logits_list:
        assert logits.shape == (4, 100)


def test_freeze_backbone():
    model = build_early_exit_resnet("resnet32", num_classes=100)
    model.freeze_backbone()
    for p in model.backbone.parameters():
        assert not p.requires_grad
    for head in [model.exit0, model.exit1, model.exit2]:
        for p in head.parameters():
            assert p.requires_grad


@pytest.mark.parametrize("strategy", ["joint", "frozen", "distill"])
def test_compute_early_exit_loss(strategy: str):
    model = build_early_exit_resnet("resnet32", num_classes=100)
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 100, (4,))
    logits_list = model(x)
    loss = compute_early_exit_loss(logits_list, y, strategy=strategy, exit_weights=[0.3, 0.5, 0.7, 1.0])
    assert loss.ndim == 0
    assert torch.isfinite(loss)
