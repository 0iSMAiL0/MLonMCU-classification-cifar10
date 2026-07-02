# Training commands (final, scoped)

Display-name map (model_registry.py):
  tiny_vgg=tiny  fast_vgg=fast  common_vgg=big  F6_coral_big=large
  F4_small=separable_small  F4_coral_mobilenet=separable_medium  F4_big=separable_large

Both runs save per-epoch history CSVs to `<out>/history/` (CSVLogger) and the
INT8 + edgetpu-ready tflite to `<out>/tflite/`. Re-running skips finished models.

## 1. Standardized `tiny` — completes the MAIN plots + cross-board with MAX
The other 7 standardized models are already in `coral_out/`. Only `tiny` (new
[16,32,64]x1 = MAX tiny, 2.80 MMAC) is missing. Train wherever (GPU/CPU):
```bash
python coral_train_colab.py --models tiny_vgg \
    --epochs 150 --out coral_out
```

## 2. Raw (no-standardization) `tiny` only — on CPU (small model)
Scoped to just tiny: standardization is ~free on the board (78us), so raw's
benefit is deployment SIMPLICITY (camera bytes feed the model directly, no LUT),
not speed. tiny is small enough to train on CPU.
```bash
python coral_train_colab.py --models tiny_vgg \
    --epochs 150 --no-standardize --out coral_out_raw
```
(CPU is slower per epoch; tiny is tiny so it's tolerable. Use the SAME epochs/
device for both so the std-vs-raw training-time comparison is fair.)

After training:
- standardized tiny -> coral_out/      then: prep_board_model.py tiny_vgg        (LUT camera path)
- raw tiny          -> coral_out_raw/  then: prep_board_model.py tiny_vgg --raw   (camera bytes direct, no LUT)

## The std-vs-raw comparison (tiny, both ways)
- training time: history CSV rows x per-epoch time (same epochs/device)
- accuracy: host int8 (results.json) + on-board (classify_cifar_file 2000-img report)
- camera path: standardized needs the 256x3 LUT (~78us/frame); raw feeds camera
  bytes straight in (no LUT). On-board pipeline: acquisition ~24ms dominates BOTH,
  so runtime difference is negligible — the story is SIMPLICITY, not speed.