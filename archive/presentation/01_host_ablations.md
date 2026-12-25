# Host model search (TensorFlow/Keras) — what each technique bought

Before touching the boards, we ran a controlled CIFAR-10 ablation campaign on the
host to *arrive at* a good, deployable architecture and to measure what each ML
technique actually contributes. Two passes:

- **Run 1** — 35-epoch screening (Adam) to compare many ideas cheaply.
- **Run 2** — 200-epoch finalists (SGD + momentum + cosine + weight decay, proper
  **45k train / 5k val / 10k test** split) to push the best ideas to convergence.

All accuracies are on the held-out **10k test set**; "INT8" is after full
post-training integer quantization. Full table: `data/host_ablations.csv`.
Figure: `plots/accuracy_vs_size.png` (accuracy vs params, MAX78000-legal flagged).

## Final numbers (run 2)
| model | role | float | INT8 | params | MMAC | MAX78000 |
|---|---|---:|---:|---:|---:|:--:|
| **F1_vgg_deep** | **common model (both boards)** | 0.9055 | **0.9036** | 289,649 | 38.6 | ✅ |
| F2_resnet20 | residual comparison | 0.9073 | 0.9052 | 274,049 | 40.8 | ✅ |
| F4_coral_mobilenet | Coral, ultra-efficient | 0.9067 | 0.9061 | 142,225 | **0.89** | ❌ depthwise |
| F5_KD_vgg_from_coral | F1 via distillation | 0.9029 | 0.9001 | 289,649 | 38.6 | ✅ |
| F6_coral_big | Coral, max accuracy | **0.9209** | **0.9203** | 1,150,673 | 152.8 | ❌ too big |

## What affected accuracy — ranked by impact
**Helped:**
1. **Training to convergence (biggest lever).** Same architecture went from
   **86.3 % → 90.6 %** just by training 200 epochs (SGD) vs 35 (Adam). Run-1's
   "regularization looks harmful" was a *symptom of under-training*, not real.
2. **SGD + momentum + cosine > Adam** by **+4.2 pts** at identical arch/epochs —
   SGD finds flatter/better minima for CNNs.
3. **Global-Average-Pool head** — cut params ~6× vs Flatten→Dense *and* made the
   model MAX78000-legal (FC ≤ 1024), with no accuracy cost.
4. **Depth > width** — deeper (289K) beat wider (375K) by **+5 pts with fewer
   params**.
5. **BatchNorm** — enables stable training at the high LR the winning recipe uses;
   folds into the conv at quantization → free on-device.
6. **Augmentation + dropout + weight decay** — why the long-trained models hit
   ~90 % without over-fitting (raise the ceiling; cost early accuracy).
7. **Depthwise-separable convs (Coral only)** — ~40× fewer MACs at same accuracy.

**No gain / negative (honest negatives):**
- **Knowledge distillation: no gain** (90.3 % vs 90.6 %). KD only pays when the
  teacher is *clearly* stronger; ours was barely above the student. Re-distilling
  from the 92.1 % teacher with tuned α/T is the fix.
- **Flatten head with too many channels** — breaks MAX78000's FC ≤ 1024 (dead-end).
- **Avg vs max pool, L1 vs L2** — within noise at this scale.
- **INT8 quantization: essentially free** — every model lost < 0.3 pt.

**Headline:** the MAX78000's ~432 KB budget costs only ~**1.7 pts** (best legal
90.4 % INT8 vs unconstrained Coral 92.0 %) — and the *recipe* (long SGD training)
mattered far more than any single architectural trick.

## Correctness & no-leakage (talking points)
- **Params/MACs** hand-derived and match the analyzer (e.g. F1 = 289,649;
  A1 ≈ 10.3 MMAC ✓).
- **No leakage:** gradients only saw train; normalization stats + INT8 calibration
  from **train only**; strict 45k/5k/10k disjoint split; selection on val, report
  on untouched test.
- **"val ≥ train during training" is a metric artifact**, not leakage: train-acc is
  on *augmented* images, a running epoch average, with dropout/BN active; val is
  clean at epoch end. Final held-out **val ≈ test** (gap ≤ 0.4 pt) → reported test
  accuracy is real. (The *same* QAT artifact shows on the MAX78000 curves — the
  train line sits above val for the same reason; see `plots/train_curves_*.png`.)