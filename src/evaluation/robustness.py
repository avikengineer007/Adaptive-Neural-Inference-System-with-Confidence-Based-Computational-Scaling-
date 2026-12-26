import torch
import torch.nn.functional as F


def add_gaussian_noise(x: torch.Tensor, std: float = 0.15) -> torch.Tensor:
    """Add Gaussian noise to normalized input tensors."""
    return x + torch.randn_like(x) * std


def adjust_brightness(x: torch.Tensor, shift: float = 0.5) -> torch.Tensor:
    """Shift brightness of normalized input tensors."""
    return x + shift


def gaussian_blur_batch(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Apply simple box/average blur to simulate camera defocus."""
    pad = kernel_size // 2
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)


def generate_ood_noise(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Generate out-of-distribution random noise inputs."""
    return torch.randn(*shape, device=device)
