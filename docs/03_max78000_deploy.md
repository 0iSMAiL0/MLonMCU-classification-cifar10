# MAX78000 deployment — toolchain & training

The MAX78000 uses its own PyTorch flow (**ai8x**), not TensorFlow. The host VGG
recipe was re-implemented there and run through quantization-aware training (QAT)
→ synthesis → C.

## Pipeline
```
ai8x-training (PyTorch)              ai8x-synthesis
  define maxvgg_{tiny,fast,common}     ai8xize.py:
  train float -> QAT (fake-quant)        checkpoint + yaml -> C project
  -> quantized .pth.tar                   (cnn.c register config + weights.h)
                                          -> build (GCC) -> flash (OpenOCD)
```
- **QAT**, not post-training quant: the network learns to tolerate the MAX78000's
  integer arithmetic (per-layer power-of-2 requantization), so accuracy holds.
- **Weights live in the accelerator's 442 KB SRAM**, loaded once from flash by
  `cnn_load_weights()`; inference then never touches flash — that's why it's fast
  and low-energy. (Memory note for the talk: flash = cold storage; the model
  *executes* from dedicated CNN weight + data SRAM.)

## Training curves (see plots/)
`plots/train_curves_{tiny,fast,common_8bit,common_4bit}.png` — per-epoch
**train + val Top-1 accuracy and loss**, with the **QAT-start epoch marked** and
the **deployed (quantized) best** annotated.

Two things these curves show nicely:
1. **The QAT transition (≈ epoch 209).** Float val plateaus a bit higher; the
   moment fake-quantization turns on, loss jumps and accuracy steps down to the
   *quantized* regime — which is what actually deploys. e.g. common: float peak
   ~89.7 % → deployed **88.74 %** (8-bit). A clean, honest "cost of quantization"
   picture.
2. **train > val is expected** (not leakage): train accuracy is measured on
   *augmented* images with dropout/BN active; val is clean. Same artifact as the
   host campaign.

## Deployed accuracy (QAT best, from the logs in data/training_logs/)
| model            | deployed Top-1 | weights |
|------------------|---------------:|---------|
| common (8-bit)   | **88.74 %**    | 8-bit   |
| common (4-bit)   | **87.96 %**    | 4-bit   |
| fast (8-bit)     | 80.8–82.2 %    | 8-bit   |
| tiny (8-bit)     | 75.4–76.5 %    | 8-bit   |

**4-bit common is only 0.8 pt below 8-bit** for half the weight memory and
identical latency — the key quantization result, later **confirmed on-board** to
~87–89 % (see `05_accuracy_onboard.md`).

> Ranges for fast/tiny: both a plain and an early-QAT / no-KD variant were trained;
> the curves and `data/training_logs/` hold the exact per-run numbers.

## Three on-board firmware families built from each synthesized model
- **`*_eval`** — streams the CIFAR test set over UART → measured accuracy (`05`).
- **`*_cpu`** — same net in software (CMSIS-NN) on the M4 → CPU baseline (`06`).
- **`*_cam`** — live OV7692 camera classification, best-of-N (`07`).
The accelerator latency itself is measured by the standard synthesized
known-answer test (`04`).