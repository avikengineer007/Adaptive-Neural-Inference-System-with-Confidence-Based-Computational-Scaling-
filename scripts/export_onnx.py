import argparse
import os
import torch
from src.models.early_exit import build_early_exit_resnet


def export_to_onnx(
    arch: str = "resnet32",
    num_classes: int = 100,
    ckpt_path: str | None = None,
    out_path: str = "checkpoints/ee_resnet32.onnx",
    input_size: int = 32,
) -> None:
    """Export EarlyExitResNet to ONNX with dynamic batch size."""
    model = build_early_exit_resnet(arch=arch, num_classes=num_classes)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    dummy = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["input"],
        output_names=["exit0", "exit1", "exit2", "exit3"],
        dynamic_axes={"input": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"Exported ONNX model to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export EarlyExitResNet to ONNX")
    parser.add_argument("--arch", type=str, default="resnet32")
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out", type=str, default="checkpoints/ee_resnet32.onnx")
    parser.add_argument("--input-size", type=int, default=32)
    args = parser.parse_args()
    export_to_onnx(args.arch, args.num_classes, args.ckpt, args.out, args.input_size)
