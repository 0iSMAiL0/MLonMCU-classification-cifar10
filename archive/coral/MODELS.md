# Coral model set — the 8 models

All target the **Coral Dev Board Micro (Edge TPU)**, INT8. Architectures in
`coral_models.py`; training in `coral_train_colab.py`. Params/MMAC are computed
(SeparableConv2D counted correctly = depthwise + pointwise).

| # | name | technique | params | MMAC | role | status |
|---|------|-----------|-------:|-----:|------|--------|
| 1 | `F4_coral_mobilenet` | depthwise-separable `[64,128,256]×2` | 142,218 | 21.3 | separable baseline | ✅ trained (artifact) |
| 2 | `F6_coral_big` | plain conv `[64,128,256]×2` | 1,150,666 | 152.8 | **accuracy ceiling** | ✅ trained (artifact) |
| 3 | `F4_big` | separable `[96,192,384]×3`, stem 48 | 512,362 | 76.0 | **higher-acc separable** | ⬜ train on Colab |
| 4 | `F4_small` | separable `[32,64,128]×1`, stem 16 | 14,442 | 2.3 | **low-latency separable** | ⬜ train on Colab |
| 5 | `common_vgg` | plain conv `[32,64,128]×2` (= MAX common / F1) | 289,642 | 38.6 | Coral↔MAX parity, no KD | ⬜ train on Colab |
| 6 | `fast_vgg` | plain conv `[32,64,128]×1` (= MAX fast) | 95,210 | 10.3 | Coral↔MAX parity | ⬜ train on Colab |
| 7 | `KD1_F4small_from_F4big` | KD: student F4_small ← teacher F4_big | 14,442 | 2.3 | same-family distillation | ⬜ train on Colab |
| 8 | `KD2_fast_from_F6` | KD: student fast_vgg ← teacher F6 | 95,210 | 10.3 | distill toward ceiling | ⬜ train on Colab |

## The experiments these enable
- **Separable accuracy ladder** (#4 → #1 → #3): F4_small → F4 → F4_big — accuracy vs
  MMAC/latency, all depthwise-separable (the Edge-TPU-native family).
- **Coral ↔ MAX78000 parity** (#5, #6): the *same* `common`/`fast` nets run on both
  boards → a true cross-accelerator comparison (Edge TPU vs MAX78000 CNN).
- **Knowledge distillation, done right** (#7, #8):
  - **KD1** — student `F4_small` ← teacher `F4_big` (same separable family, teacher
    purpose-built strong). Does KD lift the tiny separable net?
  - **KD2** — student `fast` ← teacher `F6` (92%, the ceiling). Big teacher-student
    gap → the case where KD theory says it *should* help. Re-do of the earlier failed
    F5 (whose teacher was too weak) with a strong teacher.

## Already-trained artifacts (reuse — no retrain needed, just edgetpu-compile)
In `existing_artifacts/`:
- `F4_coral_mobilenet.keras` / `_int8.tflite` — float 90.67 % / INT8 90.61 % (host)
- `F6_coral_big.keras` / `_int8.tflite` — float 92.09 % / INT8 92.03 % (host)
- `F1_vgg_deep.keras` / `_int8.tflite` — the MAX common (= `common_vgg`), 90.4 % INT8

> Reference accuracies are **host** numbers. None has been **edgetpu-compiled or run
> on the Coral board yet** — that's STEP 2/3 in `README_COLAB.md`. After training,
> `F4_coral_mobilenet`/`F6` can either be reused from here or retrained for a uniform
> pipeline (the script will if you pass their names).

## ⚠️ MMAC correction
The old `results.csv` listed `F4_coral_mobilenet` as **0.89 MMAC** — that was a
**bug**: the counter skipped `SeparableConv2D` layers. The real value is **~21
MMAC** (hand-verified). Use the numbers in this table / `coral_models.py`, not the
old CSV, for any Coral MMAC claim in the slides.