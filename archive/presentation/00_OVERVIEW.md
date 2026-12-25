# CIFAR-10 on MCUs — project overview (presentation pack)

Image classification (CIFAR-10) deployed and **measured on two edge AI MCUs**:
the **Maxim MAX78000FTHR** (CNN hardware accelerator) and the **Coral Dev Board
Micro** (Edge TPU). The work has two halves:

1. **Host model search (TensorFlow/Keras)** — a clean ablation campaign to *arrive
   at* a good, deployable architecture (not copy a named one), measuring what each
   ML technique actually buys. → `01_host_ablations.md`, `02_architectures.md`
2. **MAX78000 deployment (PyTorch / ai8x + QAT)** — port the chosen architecture
   as a size ladder (tiny / fast / common), quantize, synthesize to C, and
   **measure everything on the real board**: latency, accuracy, CPU-vs-accelerator
   speedup, live camera, clock scaling. → `03`–`07`.

## The deployed models (size ladder for the MAX78000)
| model  | params  | weight (8-bit) | MMAC | role |
|--------|--------:|---------------:|-----:|------|
| tiny   |  24,112 |  24 KB | 2.8  | lowest latency |
| fast   |  94,304 |  92 KB | 10.3 | middle ground |
| common | 287,840 | 282 KB | 38.6 | highest accuracy (8-bit & 4-bit) |

All are self-derived VGG-style nets (3×3 convs + BN + ReLU + max-pool + global
average pool + small FC). No ResNet/MobileNet copied — see `02_architectures.md`
for why (we *tested* a ResNet variant; it didn't beat our tuned VGG).

## Headline measured results (all on the actual MAX78000FTHR)
| model  | accuracy (QAT) | accel latency @50 MHz | M4 CPU @100 MHz | accel speedup |
|--------|---------------:|----------------------:|----------------:|--------------:|
| tiny   | 75.4 / 76.5 %  |   **673 µs**          | 83.8 ms         | **125×** |
| fast   | 80.8 / 82.2 %  |  **1248 µs**          | 268 ms          | **215×** |
| common (8-bit) | **88.74 %** | **2630 µs**     | 930 ms          | **354×** |
| common (4-bit) | **87.96 %** | **2630 µs** (same) | — (q7 only)  | — |

*(accuracy: two figures where both a no-KD and an early-QAT run exist; see curves.)*

## Three things to say in the talk
1. **The recipe beat the trick.** Long SGD+cosine training moved the same
   architecture +4 pts; no single regularizer or skip-connection mattered as much.
2. **4-bit ≈ 8-bit on common** (87.96 % vs 88.74 %, **−0.8 pt**) for **half** the
   weight memory and *identical* latency — quantization is nearly free here.
3. **The accelerator's advantage grows with model size** (125→215→354×), at *half*
   the CPU's clock — because it does ~64 MACs/cycle in parallel vs the M4's ~1.
   CPU time ∝ MACs; accelerator time is sub-linear in MACs.

## How to read this folder
```
00_OVERVIEW.md            this file
01_host_ablations.md      TF/Keras campaign: what each technique bought (+ table)
02_architectures.md       the architectures tested and the deployment choice
03_max78000_deploy.md     toolchain: ai8x training -> QAT -> synthesis -> C
04_measured_latency.md    accelerator latency + per-layer MAC breakdown (measured)
05_accuracy_onboard.md    UART test-set eval harness -> measured accuracy
06_cpu_vs_accelerator.md  CPU-only inference + per-layer CPU profiling + speedup
07_camera_and_clock.md    live camera demo + 50/25/12.5 MHz clock switch
data/                     raw: host_ablations.csv, board json, training logs, curves
plots/                    figures (regenerate with: .venv/bin/python presentation/make_plots.py)
make_plots.py             parses logs + emits all PNGs
```

All numbers here are either **measured on hardware** or taken from the training
logs / synthesis reports staged in `data/` — nothing is estimated unless the file
says "estimate" explicitly.