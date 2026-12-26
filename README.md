# Adaptive Neural Inference System with Confidence-Based Computational Scaling

A modular PyTorch system for confidence-based dynamic early-exit inference on CIFAR-100 (with Tiny-ImageNet extension).

## Project Structure
- `configs/base.yaml`: Default dataset, model, and training configuration.
- `docs/DESIGN.md`: System architecture and design decisions.
- `src/data/datasets.py`: Deterministic train/val/test DataLoaders for CIFAR-100 and Tiny-ImageNet.
- `src/models/resnet_cifar.py`: CIFAR-style ResNet-14, 20, 32, and 56 backbones.
- `src/models/early_exit.py`: `EarlyExitResNet` with 3 intermediate exit heads + final head (4 exits).
- `src/inference/calibration.py`: Post-hoc temperature scaling and ECE calculation.
- `src/inference/policies.py`: Exit criteria (`max_softmax`, `entropy`, `margin`, `patience`).
- `src/inference/budget_controller.py`: Validation-set threshold search and runtime `BudgetController`.
- `src/evaluation/benchmark.py`: Latency (mean/p95), FLOPs estimation, and random-exit baseline.
- `src/evaluation/robustness.py`: Gaussian noise, brightness shift, blur, and OOD noise tests.
- `scripts/`: Reproducible training (`train_baseline.py`, `train_early_exit.py`), ONNX export (`export_onnx.py`), and demo (`demo.py`).
- `tests/`: Unit tests covering all stages.

## Quick Start
```bash
# Run all unit tests
python -m pytest tests/ -v

# Train baseline ResNet-32
python -m scripts.train_baseline --config configs/base.yaml --seed 42

# Train early-exit ResNet-32 (joint, frozen, or distill)
python -m scripts.train_early_exit --strategy distill --seed 42

# Export to ONNX
python -m scripts.export_onnx --arch resnet32 --out checkpoints/ee_resnet32.onnx

# Run inference demo
python -m scripts.demo --arch resnet32 --num-samples 8 --threshold 0.6
```
