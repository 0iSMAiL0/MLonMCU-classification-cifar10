# MAX78000 via ai8x (PyTorch) — port plan

The MAX78000 cannot run a TFLite file; its `ai8x-synthesis` tool consumes a PyTorch checkpoint
trained in `ai8x-training` with hardware-emulating layers and **mandatory QAT**. So we re-implement
our chosen architectures (`../common_vgg.py`, `../fast_vgg.py`) using the `ai8x` layer API and
QAT-train them. The *architecture* is identical to the TF version; only the framework differs.

## Environment (provisioned separately from the TF venv)
- ai8x requires **Python 3.11** + **PyTorch 2.3** (CUDA 12.1, or CPU). Our RTX 5060 isn't usable
  in Ubuntu, so this runs **CPU-only** (slower, but fine for these small CIFAR nets).
- Python 3.11 is provided via `uv` (no sudo). Toolchain repos cloned to `~/MA2/MLonMCU/`:
  - `ai8x-training/`  (modeling + QAT training)
  - `ai8x-synthesis/` (quantization + C-code generation)
- Each repo gets its own `.venv` (Python 3.11) per the official install.

## ai8x re-implementation of our models (mapping)
`common_vgg` / `fast_vgg` use only MAX78000-legal ops, which map 1:1 to ai8x fused layers:
| our TF layer | ai8x equivalent |
|---|---|
| Conv2D(3x3,same,no-bias)+BN+ReLU | `ai8x.FusedConv2dBNReLU` |
| MaxPooling2D(2) before a conv | `pool_size=2, pool_stride=2` arg on the next fused layer |
| GlobalAveragePooling2D | `ai8x.FusedAvgPoolConv2d` (pool=full) or `AvgPool2d` + final classifier |
| Dense(10) logits | final `ai8x.Linear` (or 1x1 conv), ≤1024 in/out |

## Steps
1. `uv` → install Python 3.11; clone both repos; create their venvs; `pip install -r requirements.txt`.
2. Add our model classes to `ai8x-training/models/` (one for common, one for fast) + register them.
3. Train with QAT: `scripts/train_*.sh`-style command, `--qat-policy` 8-bit (and a 4-bit variant).
4. `quantize.py` → quantized checkpoint; evaluate → **real MAX78000 accuracy** for the slides.
5. (Optional) write the network YAML and run `ai8x-synthesis` to generate C + get the cycle/energy
   report (true latency/power numbers).
6. (Optional) Distiller pruning policy for the size-vs-accuracy demo.

## Outputs to collect here
- `*_qat8.pth.tar`, `*_qat4.pth.tar` checkpoints + their eval accuracy
- synthesis report (MACs, cycles, inference time, energy) per model
- a small results file mirrored into the top-level comparison matrix
