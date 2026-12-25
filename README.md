# CIFAR-10 on two microcontroller AI accelerators

I trained small image classifiers and ran them on two boards: the **Maxim
MAX78000** (CNN accelerator) and the **Google Coral Dev Board Micro** (Edge TPU).
The question was how accuracy, latency and model size trade off on real hardware,
and how much the accelerator helps compared with the CPU next to it.

Course project, Machine Learning on Microcontrollers, ETH Zürich, Spring 2026.

![Accuracy against latency for all models on both boards](archive/coral/plots/acc_vs_latency_bubble.png)

## Results

**Coral Dev Board Micro.** INT8 models, accuracy and latency measured on the board
with 2000 test images (200 per class).

| Model | Convolutions | MMAC | Accuracy | Latency |
|-------|--------------|-----:|---------:|--------:|
| tiny | plain | 2.8 | 76.3% | 0.70 ms |
| fast | plain | 10.3 | 83.8% | 0.75 ms |
| big | plain | 38.6 | 90.6% | 0.98 ms |
| large | plain | 152.8 | 93.4% | 1.23 ms |
| separable_small | depthwise separable | 2.3 | 81.7% | 0.88 ms |
| separable_medium | depthwise separable | 21.3 | 90.8% | 1.39 ms |
| separable_large | depthwise separable | 76.0 | 91.3% | 2.11 ms |

**MAX78000.** The same quantized network on the CNN accelerator (50 MHz) and on the
Cortex-M4 core (100 MHz, CMSIS-NN). Latency is measured on the board. Accuracy is
from quantization-aware training on the PC.

| Model | Accuracy | Accelerator | CPU only | Speedup |
|-------|---------:|------------:|---------:|--------:|
| tiny | 76.5% | 0.67 ms | 83.8 ms | 125x |
| fast | 82.2% | 1.25 ms | 268 ms | 215x |
| common | 88.7% | 2.63 ms | 930 ms | 354x |

What I took from it:

- Fewer operations does not mean faster. On the Edge TPU, `separable_medium` needs
  about half the operations of `big` but takes 1.4 times as long.
- The MAX78000 accelerator helps more as the model grows, because its fixed cost
  per layer is spread over more work.
- Going from 8-bit to 4-bit weights on `common` costs 0.8 points of accuracy
  (88.7% to 88.0%) and halves the weight memory. Latency stays the same.

Both boards also have a live camera demo.

## Layout

```
training/         Model definitions and training for Coral (TensorFlow/Keras)
coral_tools/      PC-side tools: prepare images and models, run and parse evaluations
deploy_coral/     C++ apps for the Coral board: batch test, UART test, live camera
deploy_max78000/  C apps for the MAX78000: UART test, CPU-only inference, live camera
max_tools/        PC-side UART test for the MAX78000
analysis/         Plotting scripts
archive/          Trained models, raw measurements, plots and working notes
```

Start with `training/coral_models.py` for the architectures and
`archive/presentation/` for the longer write-up.

## Reproduce

1. **Train for Coral:**
   `python training/coral_train_colab.py --models all --epochs 150 --out coral_out`.
   More options are in `training/TRAIN_COMMANDS.md`.
2. **Deploy to Coral:** copy a folder from `deploy_coral/` into `coralmicro/examples/`,
   load a model with `coral_tools/prep_board_model.py`, then build and flash with the
   coralmicro SDK.
3. **Deploy to the MAX78000:** generate a project with ai8x-synthesis, replace its
   `main.c` with one from `deploy_max78000/`, then build and flash with the MaximSDK.
   The projects I generated are in `archive/max78000/synthesis/`.
4. **Measure:** `coral_tools/run_coral_eval.py` for Coral,
   `max_tools/run_board_eval.py` for the MAX78000.

Some scripts in `archive/` still contain paths from my own machine.

## External tools

- Coral: TensorFlow/Keras, `edgetpu_compiler`, coralmicro SDK
- MAX78000: ai8x-training, ai8x-synthesis, MaximSDK

Files from Maxim and Arm keep their original license headers.
