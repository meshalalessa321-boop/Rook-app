# Rook training speed

## What changed

The training script now automatically uses a faster path when it detects a supported NVIDIA GPU:

- BF16 mixed-precision math, which uses less memory and can run faster on supported GPUs.
- Faster fused AdamW optimizer updates on CUDA.
- TF32 matrix multiplication where supported.
- Training speed measurements: steps per second and real non-padding training tokens per second.

On CPU-only machines, Rook stays in normal FP32 mode. The changes do not require a paid service, do not download pretrained weights, and do not change the training objective or checkpoint format.

## Important hardware reality

The standard `ubuntu-latest` GitHub Actions runner is CPU-based; it does not provide a CUDA GPU. Therefore, the GPU-specific speedups will not activate on that runner. They will activate automatically on a compatible CUDA machine, such as a supported local GPU or a free GPU notebook runtime when available.

We should not claim a speed multiplier until we benchmark the same model, data, and batch settings on the actual hardware. The new report records the device, precision, optimizer, tokens per second, and steps per second so we can compare honestly.

## GitHub Actions safeguards

- Keep expensive training workflows manually started rather than running on every commit.
- Keep concurrency limited; do not launch dozens of matrix jobs at once.
- Use the standard hosted runner unless a separate GPU service is explicitly chosen.
- Do not add paid runners, secrets, external APIs, or automatic deployment.
- Keep candidates and checkpoints isolated from the production model.
