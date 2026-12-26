# Adaptive Neural Inference System with Confidence-Based Computational Scaling

## 1. System Overview
This system implements confidence-based dynamic early-exit inference on image classification backbones (CIFAR-100 primary, Tiny-ImageNet extension). Easy inputs exit at shallow intermediate heads with low compute, while hard inputs propagate deeper through the network.

## 2. Architecture
### Backbone
- **Primary Backbone**: CIFAR-style ResNet-32 (3 stages, 5 residual blocks per stage, channels `[16, 32, 64]`, 3x3 stem, no initial max-pool).
- **Standalone Baselines**: ResNet-14 (`[2, 2, 2]` blocks) and ResNet-20 (`[3, 3, 3]` blocks) for iso-FLOPs comparison.
- **Tiny-ImageNet Extension**: Same backbone with adaptive average pooling before exit heads / final head, or stride-2 stem option for 64x64 inputs.

### Early-Exit Heads (Stage 2)
- 3 intermediate exit heads placed after Stage 1, Stage 2, and mid-Stage 3 (plus final head = 4 total exits).
- Each head: lightweight `Conv2d(1x1)` or `AdaptiveAvgPool2d(1)` + `Linear` (+ optional `BatchNorm2d`/`ReLU`) to keep exit overhead minimal.

### Training Strategies (Stage 2)
1. **Joint Training**: Weighted sum of cross-entropy losses across all exits.
2. **Frozen Backbone**: Train backbone first, freeze weights, train exit heads.
3. **Self-Distillation**: Joint training with KL-divergence distillation from the final (teacher) exit to intermediate (student) exits.

## 3. Confidence, Calibration & Scaling (Stages 3-4)
- **Exit Criteria**: Max softmax probability (MSP), normalized entropy, top-1 vs top-2 margin, and patience (consecutive exit agreement).
- **Calibration**: Post-hoc temperature scaling per exit head fit on the **validation set** (never the test set).
- **Budget Controller**: Dynamic threshold adjustment (binary/grid search or PID-style controller) on validation set to meet target average FLOPs or latency.

## 4. Evaluation & Engineering (Stages 5-6)
- **Metrics**: Top-1 accuracy, average FLOPs, mean & p95 latency (batch=1 and batched, including exit-head overhead), energy (NVML if available), exit distribution, ECE, accuracy-vs-compute curves.
- **Robustness**: Corrupted inputs (Gaussian noise, blur, brightness/contrast shifts) and OOD inputs (e.g., SVHN / random noise).
- **Reproducibility**: 3+ random seeds, YAML configs, unit tests, ONNX export, interactive demo.
