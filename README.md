# CIFAR-10 on MCU accelerators — MAX78000 vs Coral Edge TPU

Course project: train CIFAR-10 classifiers and deploy + measure them on two edge
AI accelerators — the **Maxim MAX78000** (CNN accelerator) and the **Google Coral
Dev Board Micro** (Edge TPU). This repo holds the source code only (training +
board deployment + analysis). Trained model binaries are not included; they are
reproduced by running the training.

## Layout

```
training/         Model definitions + training (TensorFlow/Keras, for Coral).
  coral_models.py       the 7 architectures (plain VGG + depthwise-separable) + MAC counter
  coral_train_colab.py  train -> INT8 quantize (edgetpu-ready tflite) -> results.json
  model_registry.py     display names, families, MAC/energy sources
  README_COLAB.md, MODELS.md, TRAIN_COMMANDS.md   how to train

coral_tools/      Host-side tooling for the Coral board.
  gen_cifar_header.py   bake CIFAR test images to the model's exact int8 input bytes
  prep_board_model.py   swap a model into the board app (blob + edgetpu tflite)
  run_coral_eval.py     stream test set to the board over USB, tally acc/latency
  parse_board_report.py parse the board's serial report -> JSON
  build_summary.py      build the per-model metrics table (MACs, latency, energy)

deploy_coral/     Coral (coralmicro) C++ apps we wrote — drop into coralmicro/examples/.
  classify_cifar_file/  baked-batch accuracy + latency + confusion on-board
  classify_cifar_eval/  UART streaming eval
  classify_cifar_cam/   live camera demo (+ std_lut.h standardization LUT)

deploy_max78000/  MAX78000 (ai8x) C we wrote — the main.c per app type.
  eval_main.c              UART test-set eval firmware
  cpu_main.c + cpu_cnn_cmsis_*.c   CPU-only (CMSIS-NN) inference, for CPU-vs-accelerator
  cam_*_main.c             live camera demos (tiny/fast/common/common_4bit)
  (the generated cnn.c / weights.h / Makefile from the ai8x synthesizer are NOT
   included — regenerate them with ai8x-synthesis; these are our edits only.)

max_tools/        Host-side UART eval harness for the MAX78000.
  run_board_eval.py, BOARD_EVAL_README.md

analysis/         Plotting / results scripts (read the CSVs the tools produce).
```

## Reproduce, briefly
1. **Train (Coral):** `python training/coral_train_colab.py --models all --epochs 150 --out coral_out`
   (see `training/TRAIN_COMMANDS.md`). Produces INT8 + edgetpu-ready tflite.
2. **Deploy (Coral):** copy `deploy_coral/<app>` into `coralmicro/examples/`, use
   `coral_tools/prep_board_model.py`, build + flash with the coralmicro SDK.
3. **Deploy (MAX78000):** synthesize with ai8x (ai8x-training + ai8x-synthesis),
   drop our `main.c` / `cnn_cmsis.c` into the generated project, build + flash in Eclipse.
4. **Measure:** `coral_tools/run_coral_eval.py` (Coral) / `max_tools/run_board_eval.py` (MAX).

## Toolchains (external, not vendored)
- Coral: TensorFlow/Keras, `edgetpu_compiler`, the **coralmicro** SDK.
- MAX78000: **ai8x-training** (PyTorch QAT) + **ai8x-synthesis**, MaximSDK, Eclipse.