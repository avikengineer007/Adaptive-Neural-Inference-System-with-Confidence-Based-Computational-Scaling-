import pytest
import torch
from src.data.datasets import get_transforms, get_dataloaders


def test_transforms_shapes():
    train_tf, eval_tf = get_transforms("cifar100")
    assert train_tf is not None
    assert eval_tf is not None

    train_ti, eval_ti = get_transforms("tiny_imagenet")
    assert train_ti is not None
    assert eval_ti is not None


def test_invalid_dataset_raises():
    with pytest.raises(ValueError, match="Unsupported dataset"):
        get_transforms("unknown_dataset")


def test_invalid_val_split_raises():
    with pytest.raises(ValueError, match="val_split"):
        get_dataloaders(dataset_name="cifar100", val_split=0.0)
    with pytest.raises(ValueError, match="val_split"):
        get_dataloaders(dataset_name="cifar100", val_split=1.0)
