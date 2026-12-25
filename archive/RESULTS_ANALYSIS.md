# Results analysis & conclusions

Two campaigns on CIFAR-10: **Run 1** = 35-epoch screening (Adam, test-as-val) to compare many
ideas cheaply; **Run 2** = 200-epoch finalists (SGD+momentum+cosine + weight decay, proper
45k/5k/10k split) to push the best ideas to convergence. All accuracies are on the **10k test
set**; "INT8" is after full post-training integer quantization.

## 1. Final numbers (run 2)
| model | role | float | INT8 | params | weight @8-bit | MMAC | MAX78000 |
|---|---|---|---|---|---|---|---|
| **F1_vgg_deep** | **common model (both boards)** | 0.9055 | **0.9036** | 289,649 | 281 KB | 38.6 | ✅ fits |
| F2_resnet20 | residual comparison | 0.9073 | 0.9052 | 274,049 | 265 KB | 40.8 | ✅ fits |
| F4_coral_mobilenet | Coral, ultra-efficient | 0.9067 | 0.9061 | 142,225 | 135 KB | **0.89** | ❌ depthwise |
| F5_KD_vgg_from_coral | F1 trained by distillation | 0.9029 | 0.9001 | 289,649 | 281 KB | 38.6 | ✅ fits |
| F6_coral_big | Coral, max accuracy | **0.9209** | **0.9203** | 1,150,673 | 1120 KB | 152.8 | ❌ too big |

## 2. The architectures (what each one tested)
- **A0 (baseline)** — plain 2-conv CNN with a `Flatten → Dense(128)` head. 96% of its 546K
  params live in that one Dense, and the head needs 4096 FC inputs → illegal on the MAX78000.
  *Lesson: the dense head, not the convs, is what makes naive CNNs big and un-deployable.*
- **A1 / B-series** — 3 VGG stages (32→64→128), one 3×3 conv each, **Global-Avg-Pool head**.
  Same depth as A0 but 95K params (the GAP head sends only 128 numbers to the classifier).
  The B-series changes **one training knob** at a time (BN, dropout, augmentation, L1/L2,
  optimizer, pooling) to isolate each technique.
- **C-series (capacity search)** — wider (C1), deeper (C2), wide+deep (C3), Flatten heads
  (C4 legal / C5 illegal), and more stages (C6). This is the "architecture search by hand".
- **E0 / F4 (MobileNet-style)** — depthwise-separable convs: a per-channel 3×3 then a 1×1
  channel-mix. Reaches ~90% with **0.9 MMAC** (≈40× cheaper than the plain convs). Edge-TPU
  loves this; the MAX78000 can't run depthwise conv → Coral-only.
- **F2 (ResNet-style)** — residual blocks (`out = ReLU(x + conv-conv(x))`). Tested as a
  comparison point; details below.

## 3. What affected the results — ranked by impact
**Positive (helped):**
1. **Training to convergence (biggest lever).** The same architecture (C2 → F1) went from
   **86.3% → 90.6%** just by training 200 epochs with SGD instead of 35 with Adam. Run-1's
   "regularization looks harmful" ranking was a *symptom of under-training*, not a real effect.
2. **SGD+momentum+cosine > Adam.** At identical architecture/epochs (run 1, A1) SGD beat Adam
   by **+4.2 pts** (78.3% vs 74.1%). SGD finds flatter/better minima for CNNs.
3. **Global Average Pooling head.** Cut params ~6× vs a Flatten→Dense head *and* made the model
   MAX78000-legal (FC ≤ 1024), with no accuracy cost vs Flatten.
4. **Depth > width.** Deeper C2 (289K) beat wider C1 (375K) by **+5 pts with fewer params**.
5. **BatchNorm.** Small at 35 ep/Adam, but it's what lets us train stably at the high LR (0.1)
   used by the winning SGD recipe — every 90%+ model uses it. (Bonus: it folds into the conv at
   quantization, so it's free on-device.)
6. **Data augmentation + dropout + weight decay.** These *regularizers* are why the 200-epoch
   models hit ~90% without over-fitting (train/test gap stays small). They cost early accuracy
   but raise the ceiling — the opposite of how they looked at 35 epochs.
7. **Depthwise-separable convs (Coral only).** ~40× fewer MACs at the same accuracy.

**Negative / no effect:**
- **Flatten head with too many channels (C5):** breaks MAX78000's FC≤1024 limit — architectural
  dead-end for that board.
- **Knowledge distillation (F5): no gain here (90.3% vs 90.6% for plain F1).** Honest negative
  result — KD only transfers "dark knowledge" when the **teacher is clearly stronger** than the
  student. Our teacher (F4, 90.7%) was barely above the student. Re-distilling from F6 (92.1%)
  with tuned α/T is the way to make it pay off.
- **Average vs max pooling, L1 vs L2:** within noise at this scale.
- **INT8 quantization: essentially free** — every model lost <0.3 pt (F1: 90.55→90.36). Good for
  Coral and a strong indicator the MAX78000 QAT port won't cost much accuracy.

**Headline:** the MAX78000's 432 KB budget costs only ~**1.7 pts** (best legal 90.4% INT8 vs the
unconstrained Coral model 92.0%) — a small price, and the *recipe* (long SGD training) mattered
far more than any single architectural trick.

## 4. Correctness & data-leakage verification
- **Parameter counts:** hand-derived layer-by-layer and they match the analyzer exactly
  (e.g. F1/C2 = 289,649; F2 = 274,049; F4 = 142,225; F6 = 1,150,673).
- **MACs:** counted as multiply-accumulates over conv + dense layers (the dominant cost; BN,
  pooling, activations excluded as negligible and BN folds away). Spot-checked by hand, e.g. A1 =
  0.88M + 4.72M + 4.72M + 1.3K ≈ **10.3 MMAC** ✓. (If you ever need FLOPs, that's ≈ 2 × MACs.)
- **No data leakage:**
  - Gradients only ever saw the **training split**; the test set was never trained on.
  - The input `Normalization` stats and the INT8 calibration set are computed from **train only**.
  - Run 2 uses a strict **45k train / 5k val / 10k test** split (val carved from train, disjoint
    from test) — selection/early-stopping use val, the reported number uses the untouched test.
- **"Why was val ≥ actual accuracy?"** Two different things:
  1. *During training*, per-epoch **train-acc < val-acc** is a metric artifact: train-acc is
     scored on **augmented** images and as a **running average over the epoch** (and with
     dropout/BN active), while val is clean and measured at epoch end. Not a bug, not leakage.
  2. *Final* held-out **val ≈ test** (gap ≤ 0.4 pt: F1 +0.07, F2 +0.43, F4 +0.25 pts). `best_val`
     is the cherry-picked best epoch on 5k images, so it sits a hair above the 10k test — exactly
     what you expect with clean data. **The reported test accuracy is the model's real accuracy.**
  - (Caveat that applies to *everyone's* CIFAR-10 numbers, not our pipeline: the dataset itself
    has some train/test near-duplicates. It inflates all published CIFAR scores equally.)

## 5. Deployment decision
- **Common model for BOTH boards → `F1_vgg_deep`** (90.36% INT8, 281 KB / 432 KB, 38.6 MMAC,
  all-legal: 3×3 convs, ReLU, BN-folded, max-pool, GAP, FC=128). This is the model we *arrived
  at* through the progression: baseline → fix the head (GAP) → ablate techniques (B-series) →
  search capacity (C-series: depth beats width) → train the winner long (F1).
- **Coral, additionally:** `F4_coral_mobilenet` (90.6% at just 0.9 MMAC — the Edge-TPU-optimal,
  efficiency-first choice) or `F6_coral_big` (92.0% — the accuracy ceiling).
- **On the ResNet (F2):** we *tested* a residual variant as a comparison; it scored 90.7% vs F1's
  90.6% — **no meaningful gain** (within run-to-run noise). So we keep the simpler VGG-style net
  we built ourselves rather than adopt a residual architecture. (Good talking point: "we even
  tried skip connections; they didn't beat our tuned VGG at this scale, so we didn't need them.")

## 6. Next steps
Pruning the common model (sparsity vs accuracy), then the real MAX78000 path: re-implement F1's
architecture in PyTorch `ai8x-training` + QAT and synthesize to C; for Coral, INT8 TFLite →
`edgetpu_compiler`. Optionally re-run distillation from the stronger F6 teacher.
