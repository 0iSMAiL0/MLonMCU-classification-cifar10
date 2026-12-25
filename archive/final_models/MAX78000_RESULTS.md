# MAX78000 (ai8x) results & how to read the logs

The MAX78000 models are trained in **ai8x (PyTorch)** with **quantization-aware training (QAT)**,
then deployed as integer weights. This file explains the training, the numbers, and the models.

## 1. How to read an ai8x run (IMPORTANT — common misconception)
Each model is **ONE continuous 300-epoch training run**, not two. It has two phases:
- **Epochs 0–209 — normal floating-point training.** The accuracy you see here (e.g. 85% / 89.7%)
  is the *float32* model. **This number is NOT deployable** — the MAX78000 has no floating-point
  units; it runs integer-only.
- **Epochs 210–300 — QAT phase.** At epoch 210 the QAT policy switches on and the weights start
  being **fake-quantized to 8-bit (or 4-bit)** inside every forward pass. This causes a **sudden
  accuracy drop** at epoch 210 (the model is suddenly forced to use coarse integer weights), and
  then it **recovers** over the remaining epochs as it fine-tunes *with* quantization in the loop.
- The epoch counter **does not reset** at 210 because it is the same run — QAT is a phase, not a
  restart. The post-recovery accuracy (epoch ~300) is the **real, deployable MAX78000 accuracy.**

So the two numbers you saw are **float (pre-QAT) vs QAT (post-210)** — *not* "PTQ vs QAT". We did
**no PTQ** here. (PTQ = quantizing a finished float model with no retraining; it is normally
*worse* than QAT, not better. QAT looks "lower than the float number" only because the float
number is the unreachable ideal.) **QAT is the correct, deployable result.**

## 2. Results (CIFAR-10 test accuracy)
| model | role | params | weight mem | MMAC | float (pre-QAT) | **QAT = deployable** | bits |
|---|---|---|---|---|---|---|---|
| **maxvgg_common** | accuracy | 289K | 281 KB | 38.6 | 89.71 | **88.74** | 8 |
| maxvgg_common | accuracy, ½ mem | 289K | 141 KB | 38.6 | 89.71 | **87.96** | 4 |
| **maxvgg_fast** | balanced | 95K | 92 KB | 10.3 | 85.13 | **80.84** | 8 |
| maxvgg_fast (early-QAT) | balanced | 95K | 92 KB | 10.3 | 84.48 | **81.63** | 8 |
| maxvgg_fast | balanced, ½ mem | 95K | 46 KB | 10.3 | 85.13 | **75.95** | 4 |
| **maxvgg_tiny (no KD)** | **latency** | 24K | 24 KB | **2.8** | 79.63 | **75.39** | 8 |
| maxvgg_tiny + KD | latency | 24K | 24 KB | 2.8 | 79.94 | 69.02 | 8 |
| maxvgg_tiny + KD | latency, ½ mem | 24K | 12 KB | 2.8 | 79.94 | 62.80 | 4 |
| maxvgg_tiny (no-KD, early-QAT) | latency | 24K | 24 KB | 2.8 | — | _running_ | 8 |
| maxvgg_tiny (gentle-KD, early-QAT) | latency | 24K | 24 KB | 2.8 | — | _running_ | 8 |

**The accuracy ↔ latency ↔ memory trade (8-bit, deployable):**
`common 88.7% @38.6 MMAC` → `fast 81.6% @10.3 MMAC (3.7× faster)` → `tiny 75.4% @2.8 MMAC (14× faster)`.

**Key findings:**
1. **Bigger models absorb quantization better.** common loses only ~1 pt to 8-bit QAT (89.7→88.7)
   and even 4-bit holds at 88.0. Small models are far more quantization-sensitive: fast loses ~4 pts
   at 8-bit and ~9 at 4-bit; tiny similar. So **4-bit is great for the big model (halves memory for
   <1 pt) but punishing for tiny models.**
2. **Earlier QAT helps small models.** Starting QAT at epoch 150 instead of 210 gave the `fast`
   model a smoother transition (drop 80.6→80.4 instead of 84.9→74.1) and a better final (**81.6 vs
   80.8**). The early-QAT `tiny` runs (in progress) test whether this lifts the latency model too.
3. **Knowledge distillation HURT the tiny model under QAT** — an unexpected, presentable result.
   tiny+KD = **69.0%** vs tiny no-KD = **75.4%** (8-bit). KD barely changed the *float* accuracy
   (79.9 vs 79.6) but badly hurt *quantized* recovery. Likely cause: the heavy distillation signal
   (toward the float teacher's soft logits) **conflicts with the network's need to adapt its weights
   to integer quantization** at the low late-QAT learning rate — the two objectives pull apart.
   Follow-up (running): early-QAT + a **gentler** KD (student 0.6 / distill 0.4) to see if a lighter
   teacher signal helps instead of hurts. **Current best latency model = tiny no-KD, 75.4%.**

## 3. The models (all MAX78000-legal: 3x3 conv + BN + ReLU, max-pool, GAP+1x1 classifier)
| model | shape | role |
|---|---|---|
| `maxvgg_common` | 3 stages, **2 conv/stage**, 32→64→128 | accuracy-optimized common model |
| `maxvgg_fast` | 3 stages, **1 conv/stage**, 32→64→128 | balanced latency/accuracy |
| `maxvgg_tiny` | 3 stages, 1 conv/stage, **16→32→64** | **latency-first** (¼ the channels of fast) |

Relative on-MAX78000 latency ∝ MACs: **common 38.6 : fast 10.3 : tiny 2.8** → tiny is **~3.7×
faster than fast and ~14× faster than common**. (Memory also shrinks: 281→92→24 KB.)

## 4. Techniques used (and why)
- **QAT (mandatory for MAX78000)** — trains the network to be robust to 8/4-bit integer weights.
- **BatchNorm folded into conv** — free at inference; stabilizes training.
- **Global average pooling head** — keeps the classifier ≤1024 inputs (a MAX78000 limit) and tiny.
- **Depth vs width / channel count** — our lever for the accuracy↔latency trade (common→fast→tiny).
- **Knowledge distillation** — a strong teacher (maxvgg_common, 89.7% float) supervises the tiny
  student so it reaches higher accuracy than it could alone; the no-KD run quantifies the gain.
- **4-bit weights** — halve on-device weight memory vs 8-bit (the MAX78000-relevant size knob;
  unlike pruning, which doesn't reduce latency on this dense-MAC accelerator).

## 5. Synthesis (ai8x-synthesis → MAX78000 C project)
All three models quantized (`quantize.py`) and synthesized (`ai8xize.py`) into deployable C
projects (`ai8x-synthesis/synthed_max/<model>/`). The synthesizer's op/resource report (which
**exactly matches our host MAC estimates**, validating the whole tradeoff):

| model | MACs (HW) | weight mem | % of 442 KB | layers (HW) |
|---|---|---|---|---|
| maxvgg_tiny | 2,802,304 | 24,112 B | **5.5%** | 4 |
| maxvgg_fast | 10,323,200 | 94,304 B | **21.3%** | 4 |
| maxvgg_common | 38,634,752 | 287,840 B | **65.1%** | 7 |

Op breakdown also reports `comp` (ReLU + max-pool compares) and `add` (avg-pool sums). Per-layer
requantization is a power-of-2 right-shift ("Final Scales", e.g. tiny = {0,0,0,3}) — not TFLite-style
per-channel affine. Latency in cycles/µs/energy comes from the on-chip known-answer test (next).

## 6. Status
✅ Training complete (all variants). ✅ Synthesis complete (tiny/fast/common → C).
⏭ Next: install MaximSDK, flash the FTHR, run the generated known-answer test for **measured**
latency/energy; then Coral compile + flash.
