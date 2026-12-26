from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.resnet_cifar import ResNetCIFAR, build_resnet


class EarlyExitHead(nn.Module):
    """Lightweight classification head for an intermediate exit."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(x).flatten(1))


class EarlyExitResNet(nn.Module):
    """ResNetCIFAR with 3 intermediate early-exit heads + 1 final head (4 exits total).

    Exit placement:
      - Exit 0: after layer1 (16 channels)
      - Exit 1: after layer2 (32 channels)
      - Exit 2: after mid-layer3 (64 channels, halfway through layer3)
      - Exit 3 (final): after full layer3 + avgpool + fc (64 channels)
    """

    def __init__(self, backbone: ResNetCIFAR, num_classes: int = 100) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.mid_l3 = max(1, len(backbone.layer3) // 2)

        self.exit0 = EarlyExitHead(16, num_classes)
        self.exit1 = EarlyExitHead(32, num_classes)
        self.exit2 = EarlyExitHead(64, num_classes)
        self.num_exits = 4

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters so only intermediate exit heads train."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward_all(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Run full network and return logits from all 4 exits."""
        out = F.relu(self.backbone.bn1(self.backbone.conv1(x)))
        f1 = self.backbone.layer1(out)
        logits0 = self.exit0(f1)

        f2 = self.backbone.layer2(f1)
        logits1 = self.exit1(f2)

        f3_mid = self.backbone.layer3[: self.mid_l3](f2)
        logits2 = self.exit2(f3_mid)

        f3_end = self.backbone.layer3[self.mid_l3 :](f3_mid)
        pooled = self.backbone.avgpool(f3_end).flatten(1)
        logits3 = self.backbone.fc(pooled)

        return [logits0, logits1, logits2, logits3]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self.forward_all(x)


def build_early_exit_resnet(
    arch: str = "resnet32",
    num_classes: int = 100,
    backbone_ckpt: Optional[str] = None,
) -> EarlyExitResNet:
    """Factory for EarlyExitResNet, optionally loading a pretrained backbone."""
    backbone = build_resnet(arch, num_classes=num_classes)
    if backbone_ckpt is not None:
        ckpt = torch.load(backbone_ckpt, map_location="cpu", weights_only=True)
        state = ckpt["model"] if "model" in ckpt else ckpt
        backbone.load_state_dict(state)
    return EarlyExitResNet(backbone, num_classes=num_classes)
