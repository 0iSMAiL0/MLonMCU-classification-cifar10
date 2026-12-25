# CIFAR-10 on MCUs — Lab Notebook

**Goal:** train a CIFAR-10 image classifier, deploy & compare it on two very different
edge accelerators — **MAX78000** and **Coral Dev Board Micro** — maximizing accuracy
while respecting each board's memory/compute limits.

**Scope (this work):** modeling + **host-side analysis** (accuracy, parameters, model
size, MACs/inference, memory-fit vs each board, and quantization effects). Physical
flashing / on-board latency-power measurement is out of scope here.

**Strategy:** build **one small "common" model** that fits the *binding* constraint
(MAX78000) and runs on both boards; then build a **larger Coral-only model** to show the
accuracy ceiling the more powerful board allows.

---

## 1. The two targets (and why they need different toolchains)

| | **MAX78000** (binding) | **Coral Dev Board Micro** |
|---|---|---|
| Compute | CNN accelerator, 64 PEs | Edge TPU, **4 TOPS** INT8 |
| Weight memory | **432 KB** @8-bit (×2/×4/×8 at 4/2/1-bit) | 128 MB flash |
| Activation memory | **512 KB**, ≤ **8192 px/channel** | 64 MB SDRAM |
| Conv | **3×3 or 1×1, stride 1 only** (downsample via pooling) | most conv types incl. depthwise |
| Activations | **ReLU / Abs only** (BN folds into conv) | broad |
| FC layers | **≤ 1024 in, ≤ 1024 out** | large |
| Max layers | 32 | large |
| Toolchain | **PyTorch + `ai8x-training` → `ai8x-synthesis` → C** | **TF/Keras → INT8 TFLite → `edgetpu_compiler`** |

*(MAX78000 numbers from the `ai8x-synthesis` README.)*

**Key consequence:** there is **no file-level "convert" path to the MAX78000.** Its
synthesis tool only ingests a PyTorch checkpoint trained in `ai8x-training` (with their
hardware-emulating layers + mandatory QAT). So the **architecture is shared, but the code
is not**: we design once, implement in Keras for Coral now, and re-implement the *same
architecture* in ai8x (PyTorch) + QAT for the MAX78000 as a later step.

## 2. Design rules for the COMMON model (derived from the table)
- Convs: **3×3 or 1×1, stride 1**; downsample with **max/avg pooling** only.
- **ReLU** activations only; **BatchNorm** is fine (folds into the preceding conv at quant).
- After flatten/GAP, **FC input ≤ 1024** → prefer **Global Average Pooling**.
- Keep total conv+FC weights **≤ 432 KB @8-bit** (more headroom at 4/2-bit).
- **No depthwise/separable conv** in the common model (MAX78000 can't; reserved for Coral).

## 3. Methodology
- **Data:** CIFAR-10 (50k train / 10k test). Inputs scaled to `[0,1]`; per-channel
  standardization done by an in-model `Normalization` layer (folds into conv-1, keeps the
  INT8 *input* clean). Channel mean ≈ (0.491, 0.482, 0.447), std ≈ (0.247, 0.243, 0.262).
- **Augmentation:** pad-4 + random 32×32 crop + horizontal flip (in `tf.data`, train only).
- **Training:** Adam (or SGD+momentum), **cosine LR decay**, logits + `from_logits=True`.
  Screening = 35 epochs; finalists re-run at 120. *No separate val split — test set is used
  for validation/reporting (standard CIFAR practice; stated for honesty).*
- **Metrics logged per model:** float32 test accuracy, **INT8 test accuracy** (full PTQ),
  parameter count, weight KB @8/4-bit, peak activation KB, total MMAC, TFLite size,
  and **MAX78000 fit verdict**. Auto-logged to `results/results.csv` + `RESULTS_TABLE.md`.
- **Techniques covered:** BatchNorm, dropout, data augmentation, L1/L2 regularization,
  optimizer/schedule, width/depth search, **INT8 post-training quantization**, weight
  bit-width analysis, **knowledge distillation** (Coral teacher → MAX78000 student),
  **pruning** (planned), and the **QAT** note for the real MAX78000 path.

## 4. Reproducibility / how to run
```bash
source .venv/bin/activate
python experiments/preflight.py            # training-free: analyze archs + check INT8 plumbing
python experiments/check_gpu.py            # after reboot: does TF actually see/use the GPU?
python experiments/run_batch.py --dry-run  # list the campaign
python experiments/run_batch.py --phases A,B,C,E     # run screening campaign
python experiments/run_batch.py --names A1_vgg_ref --epochs 120   # re-run a finalist longer
```

## 5. Environment notes
- Host: 16-core CPU, 30 GB RAM, **no working GPU yet**. TF 2.21 / Keras 3.14.
- **GPU caveat:** TF 2.21 is built for **CUDA 12.5.1 / cuDNN 9**, but the RTX 5060 is
  **Blackwell (sm_120) → needs CUDA 12.8+**. The current TF build likely *cannot* use it
  even once enabled. `check_gpu.py` confirms with a real conv forward pass; if it fails we
  either upgrade TF (`pip install -U 'tensorflow[and-cuda]'`, may not yet ship CUDA 12.8)
  or train on CPU (fine for these small models, just slower).

---

## 6. Experiment campaign

> INT8 PTQ accuracy and float accuracy are filled in after training. The architecture
> analysis below is **training-free** (computed `2026-05-30`); full table in
> `results/ARCH_ANALYSIS.md`, live results in `results/RESULTS_TABLE.md`.

### Phase A — baselines
| id | description | params | weight KB@8b | MMAC | MAX78000 |
|---|---|---|---|---|---|
| A0_baseline_orig | user's original net (aug removed) | 546,001 | 532.3 | 6.1 | **FAIL** (FC=4096, >432 KB) |
| A1_vgg_ref | 3 VGG stages, BN, GAP, dropout 0.2 — **common-model reference** | 95,217 | 92.1 | 10.3 | PASS |

### Phase B — technique ablations (one change vs A1, isolates each technique)
B1 no BatchNorm · B2 no augmentation · B3 no dropout · B4 +L2(1e-4) · B5 +L1(1e-5) ·
B6 SGD+momentum vs Adam · B7 avg-pool vs max-pool. *(all ~95K params, all PASS)*

### Phase C — capacity / architecture search
| id | description | params | weight KB@8b | MAX78000 |
|---|---|---|---|---|
| C1_wider | widths [64,128,256] | 374,737 | 364.2 | PASS (near budget) |
| C2_deeper | [32,64,128]×2 blocks | 289,649 | 281.1 | PASS |
| C3_big | [64,128,256]×2 blocks | 1,150,673 | 1120.2 | **FAIL** @8b (fits only ≤2-bit) |
| C4_flatten_ok | flatten head, 4×4×64 = **1024** | 67,057 | 64.9 | PASS (FC exactly at limit) |
| C5_flatten_fail | flatten head, 4×4×128 = **2048** | 114,417 | 110.9 | **FAIL** (FC>1024) |
| C6_4stage | 4 stages → 2×2 maps | 243,185 | 236.1 | PASS |

### Phase E — Coral-only larger model
| id | description | params | MMAC | MAX78000 |
|---|---|---|---|---|
| E0_coral_mobilenetish | depthwise-separable, [64,128,256]×2 | 142,225 | 0.9 | **FAIL** (depthwise unsupported) — *Coral-only; KD teacher* |

**12 / 16 architectures fit the MAX78000.** Depthwise-separable (E0) is very compute-light
(0.9 MMAC) — ideal for the Edge TPU but illegal on the MAX78000, which crisply motivates
the two-model strategy.

### Later phases (scripts prepared)
- **Knowledge distillation** (`distill.py`): E0/large teacher → best small student.
- **Pruning** (planned `prune.py`): magnitude pruning of the chosen common model.
- **QAT note:** the real MAX78000 model is QAT-trained in `ai8x-training` (1/2/4/8-bit);
  here we approximate its accuracy via INT8 PTQ of the same architecture.

## 7. Screening results (35 epochs, Adam+cosine) — run 1

| model | float | INT8 | params | weight KB@8b | MAX78000 | takeaway |
|---|---|---|---|---|---|---|
| C3_big | 0.901 | 0.902 | 1.15M | 1120 | FAIL | best accuracy, too big for MAX (Coral-only) |
| E0_coral_mobilenetish | 0.886 | 0.886 | 142K | 135 | FAIL | depthwise, only **0.9 MMAC** — Coral-only, great KD teacher |
| **C2_deeper** | **0.863** | **0.862** | 289K | 281 | **PASS** | **best MAX78000-legal model** (deeper beats wider) |
| C1_wider | 0.812 | 0.809 | 375K | 364 | PASS | wider but shallower → worse than C2 with fewer params |
| C6_4stage | 0.808 | 0.805 | 243K | 236 | PASS | extra downsampling didn't help |
| B6_sgd | 0.783 | 0.783 | 95K | 92 | PASS | **SGD+momentum+cosine > Adam** (A1 was 0.741) |
| B3_no_dropout | 0.783 | 0.782 | 95K | 92 | PASS | beats A1 **only because 35 ep under-trains** the regularized net |
| B2_no_aug | 0.771 | 0.770 | 95K | 92 | PASS | same caveat (aug helps at convergence, not by ep 35) |
| A0_baseline_orig | 0.779 | 0.771 | 546K | 532 | FAIL | original net; FC=4096 + too big |
| A1_vgg_ref | 0.741 | 0.737 | 95K | 92 | PASS | reference; under-trained at 35 ep |
| B1_no_bn | 0.737 | 0.735 | 95K | 92 | PASS | BN ~neutral at 35 ep / Adam |

**Findings.**
1. **Depth > width:** C2 (deeper, 289K) beats C1 (wider, 375K) by +5 pts with fewer params.
2. **Optimizer:** SGD+momentum+cosine beats Adam by ~+4 pts at equal arch/epochs → use SGD for finalists.
3. **Under-training confound:** at 35 epochs the *regularized* configs (aug+dropout) look worse than ablating them. Regularization helps at convergence, not by epoch 35 → the headline lever is **train much longer**.
4. **INT8 PTQ is essentially free** (drops < 0.5 pt everywhere) → good for Coral, encouraging for the MAX78000 QAT port.

**Why train-acc < val-acc in some epochs (not a bug, no leakage).** Controlled proof from
the logs: A1 (augmentation ON) shows val>train (ep5: train 0.600 / val 0.633); B2 (same net,
augmentation OFF) shows train>val (ep5: 0.648 / 0.637). Causes, compounding: (a) training acc
is scored on *augmented* (harder) images, val on clean ones; (b) dropout/BN make the eval-mode
net stronger than the train-mode net; (c) Keras' epoch train-acc is a running average over the
epoch (weaker early weights) vs val computed at epoch end.

**Methodology note / fix.** Screening used the 10k test set *as* validation (standard CIFAR
practice). There is **no training leakage** (gradients, normalization stats, and the INT8
representative set all come only from the train split). But to avoid selection bias when tuning,
the next run uses a proper **45k train / 5k val / 10k untouched-test** split (`val_size=5000`):
selection on val, final number on test.

**Current leaders:** MAX78000 → **C2_deeper (86.2% INT8, 281 KB)**; Coral → **C3_big (90.2%)**.
Both expected to rise substantially with longer SGD training (run 2).

## 8. Run 2 (200-epoch finalists, SGD+cosine+wd, 45k/5k/10k split) + decision
Full write-up in **`RESULTS_ANALYSIS.md`**. Headlines:
- **F1_vgg_deep** (= C2 arch, long SGD): **90.36% INT8**, 281 KB, MAX78000-legal → **chosen common model**.
- F2_resnet20: 90.52% INT8 — residual *comparison only*, **no real gain** over F1 → not adopted.
- F4_coral_mobilenet: 90.61% INT8 at **0.9 MMAC** (Coral, efficiency pick); F6_coral_big: **92.03%** (Coral ceiling).
- F5 distillation: 90.01% — **no gain** (teacher ≈ student strength); revisit with F6 as teacher.
- Biggest lever was **training to convergence** (C2 86.3% → F1 90.6%); SGD>Adam; depth>width; GAP head; INT8 ~free.
- **Leakage check:** held-out val ≈ test (gap ≤ 0.4 pt) → reported test accuracy is genuine.

**Decision:** common model = **F1_vgg_deep** (VGG-style, arrived at via A→B→C→F, no ResNet).
**Next:** pruning, then ai8x QAT port (MAX78000) + edgetpu_compiler (Coral).
