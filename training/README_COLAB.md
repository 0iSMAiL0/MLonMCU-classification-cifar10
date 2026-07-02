# Coral model set — train on Colab, deploy to the Edge TPU

Everything needed to train the 8-model Coral set on Google Colab (free GPU),
quantize to INT8, compile for the Edge TPU, and run on the Coral Dev Board Micro.

## Does a regular .tflite run on the TPU? — No. Two requirements:
1. **Full INT8 quantization** (weights *and* activations int8, int8 in/out). A
   plain float `.tflite` runs on CPU only. No special "TPU training" needed —
   standard TF + post-training INT8 (what `coral_train_colab.py` does) is enough.
2. **`edgetpu_compiler`** — maps the INT8 ops onto the TPU → `*_edgetpu.tflite`.
   Ops it can't map fall back to CPU. **Depthwise-separable convs map well**
   (that's why the F4 family is the Coral-native choice).

So: **train → INT8 .tflite → edgetpu_compiler → run on board.** QAT is only needed
if PTQ drops accuracy too much (it doesn't here — INT8 ≈ float in our tests).

## The 8 models (see MODELS.md for the full table)
| # | name | what | train? |
|---|------|------|--------|
| 1 | F4_coral_mobilenet | depthwise-sep baseline | have (reuse) |
| 2 | F6_coral_big | accuracy ceiling | have (reuse) |
| 3 | **F4_big** | deeper/wider separable → higher acc | **train** |
| 4 | **F4_small** | slimmer separable → low MMAC/latency | **train** |
| 5 | **common_vgg** | the MAX 'common' net (Coral↔MAX compare) | **train** |
| 6 | **fast_vgg** | the MAX 'fast' net (Coral↔MAX compare) | **train** |
| 7 | **KD1_F4small_from_F4big** | F4_small student ← F4_big teacher | **train** |
| 8 | **KD2_fast_from_F6** | fast student ← F6 teacher | **train** |

(1 & 2 already have trained `.keras` + INT8 `.tflite` in `existing_artifacts/` — you
only need to **edgetpu-compile** them, no retrain. But you can retrain them too for a
consistent pipeline; the script will if you pass their names.)

---

## STEP 1 — Train on Colab (GPU)

1. Open **https://colab.research.google.com** → New notebook → **Runtime ▸ Change
   runtime type ▸ GPU (T4)**.
2. Mount Drive + upload this folder (or `git clone` your repo), then:

```python
from google.colab import drive; drive.mount('/content/drive')
# put coral_package/ somewhere on Drive, e.g. /content/drive/MyDrive/coral_package
%cd /content/drive/MyDrive/coral_package
```

3. Train everything (≈ a few hours on a T4 for all 8; KD models auto-run after
   their teachers). Output (checkpoints, tflite, results.json) goes to Drive so a
   disconnect never loses progress — **re-running skips finished models**:

```python
!python coral_train_colab.py --models all --epochs 150 \
    --out /content/drive/MyDrive/coral_out
```

Or train in stages (recommended if sessions time out — **teachers before students**):
```python
# teachers + parity nets first
!python coral_train_colab.py --models F4_big,F6_coral_big,F4_small,common_vgg,fast_vgg \
    --epochs 150 --out /content/drive/MyDrive/coral_out
# then the KD students (need F4_big and F6 done)
!python coral_train_colab.py --models KD1_F4small_from_F4big,KD2_fast_from_F6 \
    --epochs 150 --out /content/drive/MyDrive/coral_out
```

Results land in `coral_out/`:
- `checkpoints/<name>.keras` — best-val model (ModelCheckpoint, crash-safe)
- `tflite/<name>_int8.tflite` — full-INT8, **edgetpu-ready**
- `results.json` — float + INT8 accuracy, params, MMAC, tflite size per model

> Crash-safe by design (the lesson from the earlier reboot): every epoch saves the
> best checkpoint, and finished models are skipped on re-run.

---

## STEP 2 — Compile for the Edge TPU

On a Linux machine with the compiler (install:
`echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list && sudo apt update && sudo apt install edgetpu-compiler`):

```bash
cd coral_out/tflite
for f in *_int8.tflite; do edgetpu_compiler -s "$f"; done
# produces *_int8_edgetpu.tflite + a log showing how many ops mapped to the TPU
```
Read the compiler log: it reports **"N/M ops mapped to Edge TPU"**. The separable
F4 family should map ~fully; the plain-conv VGGs map their convs too. Anything
left on CPU is reported — note it for the slides.

---

## STEP 3 — Run on the Coral Dev Board Micro

Copy the `*_edgetpu.tflite` to the board and run inference with the PyCoral /
libcoral runtime (the MLonMCU/coralmicro examples). Measure:
- **latency** (the runtime reports inference time)
- **accuracy** on the CIFAR-10 test set
→ that gives the Coral column to put next to the measured MAX78000 numbers.

---

## What to bring back for the presentation
- `results.json` (host float/INT8 accuracy + params + MMAC for all 8)
- the edgetpu_compiler logs (ops-mapped, TPU vs CPU)
- on-board latency + accuracy per model
Then we add a **Coral column** to the cross-board comparison and an
**accuracy-vs-MMAC** plot of the F4 ladder (small → F4 → big) ± KD arrows.

## Notes / gotchas
- **No in-model Normalization layer** — input is standardized in the data pipeline
  (train-only stats). This is what makes the INT8 graph fully quantizable; the old
  models had a Normalization layer that broke INT8 (don't reintroduce it).
- **MMAC correction:** the old results CSV listed F4 as 0.9 MMAC — that was a bug
  (the counter skipped SeparableConv2D). Real F4 ≈ 21 MMAC. `coral_models.py` counts
  depthwise+pointwise correctly. Use the new numbers.
- **KD reality check:** the earlier KD attempt (F5) gave no gain because the teacher
  was barely stronger than the student. Here KD1 uses a purpose-built bigger teacher
  (F4_big) and KD2 uses the strongest teacher (F6, 92%) on a weaker student (fast) —
  both have a real teacher-student gap, so KD has room to help.