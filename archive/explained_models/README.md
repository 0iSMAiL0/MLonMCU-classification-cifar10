# Explained models

Standalone, fully-written-out versions of every model in this project, so you can read
each architecture on its own (the real code in `../src/models.py` is parametric/general).

**These files are for reading only.** They are independent copies and do **not** affect the
training run. Each file is also runnable — `python explained_models/m_xxx.py` prints the Keras
`model.summary()` — but running it uses CPU and will compete with the live training, so prefer
just reading the inline shape/param comments.

Every layer is annotated like `# -> (H, W, C)   [params]`. All models output **logits**
(loss = `SparseCategoricalCrossentropy(from_logits=True)`), and all start with a per-channel
`Normalization` layer (adapted on the training set; shown un-adapted here — same shapes/params).

## Recurring building blocks
- **Conv-BN-ReLU**: `Conv2D(w,3,padding="same",use_bias=False)` → `BatchNormalization` → `ReLU`.
  3×3 stride-1 conv. `use_bias=False` because BN already has a bias (β); the conv bias would be
  redundant. BN is **folded into the conv** at quantization, so it costs nothing on-device.
- **Downsampling**: `MaxPooling2D(2)` halves H,W. (The MAX78000 has **no strided conv**, so we
  never downsample with stride — only pooling.)
- **Head**: either `GlobalAveragePooling2D` (averages each channel to one number → FC input =
  #channels, tiny + safe) or `Flatten` (keeps every pixel → FC input = H·W·C, can blow past the
  MAX78000's 1024-input FC limit).

## MAX78000 legality cheat-sheet (binding board)
conv **3×3 or 1×1, stride 1** · **ReLU** only · **FC ≤ 1024 in/out** · weights **≤ 432 KB @8-bit**
· activations ≤ 512 KB · **no depthwise/separable conv**. (Residual `Add` *is* allowed.)

## Map: experiment → architecture file → result

### Run 1 — 35-epoch screening (Adam+cosine, augmentation; test used as val)
| experiment | architecture file | float / INT8 acc | MAX78000 | what's special |
|---|---|---|---|---|
| A0_baseline_orig | `m_A0_baseline_original.py` | 0.779 / 0.771 | ❌ FC=4096 & 532 KB | your original net |
| A1_vgg_ref | `m_A1_vgg_3stage_gap.py` | 0.741 / 0.737 | ✅ | reference common model |
| B1_no_bn | `m_A1_vgg_3stage_gap.py` *(BN layers removed)* | 0.737 / 0.735 | ✅ | ablate BatchNorm |
| B2_no_aug | `m_A1_vgg_3stage_gap.py` *(same model)* | 0.771 / 0.770 | ✅ | training: no augmentation |
| B3_no_dropout | `m_A1_vgg_3stage_gap.py` *(Dropout removed)* | 0.783 / 0.782 | ✅ | ablate dropout |
| B4_l2 | `m_A1_vgg_3stage_gap.py` *(same model)* | 0.751 / 0.747 | ✅ | training: +L2 1e-4 |
| B5_l1 | `m_A1_vgg_3stage_gap.py` *(same model)* | 0.745 / 0.742 | ✅ | training: +L1 1e-5 |
| B6_sgd | `m_A1_vgg_3stage_gap.py` *(same model)* | 0.783 / 0.783 | ✅ | training: SGD+momentum |
| B7_avgpool | `m_A1_vgg_3stage_gap.py` *(AvgPool↔MaxPool)* | 0.752 / 0.754 | ✅ | avg pooling |
| C1_wider | `m_C1_vgg_wider.py` | 0.812 / 0.809 | ✅ | wider [64,128,256] |
| C2_deeper | `m_C2_vgg_deeper.py` | **0.863 / 0.862** | ✅ | **best MAX-legal (deeper)** |
| C3_big | `m_C3_vgg_big.py` | **0.901 / 0.902** | ❌ 1120 KB | best acc, Coral-only |
| C4_flatten_ok | `m_C4_vgg_flatten_ok.py` | 0.751 / 0.749 | ✅ | Flatten head, FC=1024 (limit) |
| C5_flatten_fail | `m_C5_vgg_flatten_fail.py` | 0.779 / 0.776 | ❌ FC=2048 | Flatten head too wide |
| C6_4stage | `m_C6_vgg_4stage.py` | 0.808 / 0.805 | ✅ | 4 stages → 2×2 |
| E0_coral_mobilenetish | `m_E0_mobilenetish.py` | 0.886 / 0.886 | ❌ depthwise | Coral-only, 0.9 MMAC |

### Run 2 — 200-epoch finalists (SGD+cosine+weight-decay; real 45k/5k/10k split)
| experiment | architecture file | target | what's special |
|---|---|---|---|
| F1_vgg_deep | `m_C2_vgg_deeper.py` *(same shape as C2)* | MAX78000 | C2 retrained long with SGD |
| F2_resnet20 | `m_F2_resnet20.py` | MAX78000 | NEW: MAX-legal ResNet (residual Add) |
| F4_coral_mobilenet | `m_E0_mobilenetish.py` *(same shape as E0)* | Coral | E0 retrained long; KD teacher |
| F5_KD_vgg_from_coral | `m_C2_vgg_deeper.py` *(same shape as C2/F1)* | MAX78000 | student trained by **distillation** from F4 |
| F6_coral_big | `m_C3_vgg_big.py` *(same shape as C3)* | Coral | C3 retrained long (high ceiling) |

**Takeaway:** there are 10 distinct architectures across all 21 experiments. The B-series isolates
*training* techniques on one fixed architecture; the F-series re-trains the best shapes for longer
with a better recipe (and adds distillation).
