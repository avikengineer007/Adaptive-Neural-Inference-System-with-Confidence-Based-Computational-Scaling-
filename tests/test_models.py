import pytest
import torch
from src.models.resnet_cifar import build_resnet


@pytest.mark.parametrize("arch", ["resnet14", "resnet20", "resnet32", "resnet56"])
def test_resnet_forward_shapes(arch: str):
    model = build_resnet(arch, num_classes=100)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 100)

    pooled, feats = model.forward_features(x)
    assert pooled.shape == (4, 64)
    assert len(feats) == 3
    assert feats[0].shape == (4, 16, 32, 32)
    assert feats[1].shape == (4, 32, 16, 16)
    assert feats[2].shape == (4, 64, 8, 8)


def test_resnet_tiny_imagenet_shape():
    model = build_resnet("resnet32", num_classes=200)
    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out.shape == (2, 200)


def test_unknown_arch_raises():
    with pytest.raises(ValueError, match="Unknown arch"):
        build_resnet("resnet999")
