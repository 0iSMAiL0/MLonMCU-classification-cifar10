# Presentation pack — CIFAR-10 on MCUs (MAX78000 + Coral)

Curated, self-contained set of results + analysis + figures for the slides.
Start with **`00_OVERVIEW.md`**. Everything here is **measured on hardware** or
parsed from the staged training logs / synthesis reports — nothing invented.

## Documents (read in order)
| file | what's in it |
|------|--------------|
| `00_OVERVIEW.md`           | the whole story in one page + headline numbers |
| `01_host_ablations.md`     | TF/Keras campaign: what each ML technique bought |
| `02_architectures.md`      | architectures tested + why VGG (not ResNet/MobileNet) |
| `03_max78000_deploy.md`    | ai8x toolchain, QAT, training curves, deployed accuracy |
| `04_measured_latency.md`   | accelerator latency + per-layer MAC breakdown (measured) |
| `05_accuracy_onboard.md`   | UART test-set eval harness → measured on-board accuracy |
| `06_cpu_vs_accelerator.md` | CPU-only inference, per-layer CPU profiling, speedup |
| `07_camera_and_clock.md`   | live camera demo + 50/25/12.5 MHz clock switch |

## Figures (`plots/`)
| figure | shows | used in |
|--------|-------|---------|
| `train_curves_common_8bit.png` | train/val acc+loss, QAT marked, deployed best | 03 |
| `train_curves_common_4bit.png` | same, 4-bit (87.96 %) | 03 |
| `train_curves_fast_8bit.png`   | fast training curves | 03 |
| `train_curves_tiny_nokd_8bit.png` | tiny training curves | 03 |
| `accuracy_vs_size.png`         | host ablations: INT8 acc vs params, MAX-legal flagged | 01/02 |
| `cpu_vs_accel_speedup.png`     | CPU vs accelerator latency + 125/215/354× | 06 |
| `perlayer_cpu_{tiny,fast,common}.png` | measured per-layer CPU time | 06 |
| `board_perclass_common_4bit.png` | measured on-board per-class accuracy | 05 |
| `confusion_<model>.png`        | on-board confusion matrix *(after re-running eval, see below)* | 05 |

## Data (`data/`)
- `host_ablations.csv` — every TF/Keras experiment (params, MACs, float/INT8 acc, fit).
- `training_logs/*.log` — ai8x QAT logs (source of the training curves).
- `curve_*.csv` — per-epoch train/val acc+loss parsed from the logs (for re-plotting).
- `common_4bit.json` — on-board eval output (accuracy, per-class, latency).

## Regenerating the figures
```bash
# from the PROJECT root:
.venv/bin/python presentation/make_plots.py
```
Parses the logs in `data/training_logs/`, the CSV, and any board-eval JSON under
`../results/board/`, and writes all PNGs into `plots/`.

## To add confusion-matrix plots
The board JSON currently has per-class accuracy but not the full confusion matrix.
`board_eval/run_board_eval.py` was updated to **save the confusion matrix + class
list**, so just re-run the eval per model, then re-run `make_plots.py`:
```bash
.venv/bin/python board_eval/run_board_eval.py --port /dev/ttyACM0 \
    --model common_4bit --n 1000 --balanced --out results/board/common_4bit.json
.venv/bin/python presentation/make_plots.py        # now emits confusion_common_4bit.png
```
(Use `--n 1000 --balanced` for a smoother matrix; 100 was just the quick check.)

## Still open (not in scope of these measured results)
- **Coral** numbers come from the host campaign (F4/F6); the on-board Coral
  tradeoff retrain is pending (to be done on Colab with a checkpoint callback).
- Confusion matrices: re-run the eval (above) to populate them.