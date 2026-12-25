# Final models — deployment package & comparison matrix

The curated set of models we actually deploy/compare, plus every quantization/optimization
variant for the slides. Architectures are the standalone `*.py` here; trained TensorFlow
artifacts are in `artifacts/`; the MAX78000 PyTorch (ai8x) ports live in `ai8x/`.

## The chosen models
| file | role | board(s) | params | MMAC | MAX78000 fit |
|---|---|---|---|---|---|
| `common_vgg.py` | **accuracy-optimized common model** | MAX78000 + Coral | 289,649 | 38.6 | ✅ 281 KB |
| `fast_vgg.py` | **latency-optimized** (fewer ops) | MAX78000 + Coral | 95,217 | 10.3 | ✅ 92 KB |
| `coral_mobilenet.py` | Coral, efficiency (depthwise) | Coral only | 142,225 | 0.89 | ❌ depthwise |
| `coral_big.py` | Coral, max accuracy | Coral only | 1,150,673 | 152.8 | ❌ 1120 KB |

*(ResNet was tested (F2) and gave no real gain over `common_vgg`, so it is not part of the final
set — see `../RESULTS_ANALYSIS.md`.)*

## Comparison matrix (test-set accuracy)
"QAT" means: **MAX78000 models → ai8x quantization-aware training** (the real on-device numbers);
**Coral models → TF-MOT QAT** (via the `tf_keras` shim). PTQ = post-training INT8. Pruned = magnitude
pruning then INT8.

| model | float32 | PTQ INT8 | QAT INT8 | Pruned INT8 | notes |
|---|---|---|---|---|---|
| common_vgg (F1) | 0.9055 | **0.9036** | _ai8x: pending_ | _pending_ | MAX78000 = ai8x 8-bit (+4-bit variant) |
| fast_vgg        | _pending_ | _pending_ | _ai8x: pending_ | _pending_ | ~3.7× fewer MACs than common |
| coral_mobilenet (F4) | 0.9067 | 0.9061 | _tfmot: pending_ | _pending_ | Coral only |
| coral_big (F6)  | 0.9209 | 0.9203 | _tfmot: pending_ | _pending_ | Coral only, accuracy ceiling |

## How each variant is produced
- **PTQ INT8** — `src/common.to_int8_tflite()` (full-integer, int8 in/out). Already near-lossless here.
- **QAT INT8**
  - MAX78000: re-implement the architecture in `ai8x` layers, train with QAT (8-bit; also 4-bit
    for the weight-memory tradeoff), quantize + (optionally) synthesize to C. See `ai8x/README.md`.
  - Coral: `tf_keras` + `tensorflow_model_optimization` `quantize_model`, fine-tune, export INT8 TFLite.
- **Pruning** — magnitude pruning (TF-MOT for Coral; ai8x/Distiller policy for MAX78000), then INT8.
  ⚠️ Pruning reduces **model size**, NOT latency, on the MAX78000 and Edge TPU (both run dense MAC
  arrays and don't skip zeros). For *speed* we use `fast_vgg` (fewer channels = fewer MACs).

## Latency expectation (MAX78000, ∝ MACs)
common_vgg 38.6 MMAC  →  fast_vgg 10.3 MMAC  ≈ **~3–4× faster**, for ~3 pts less accuracy.
Exact cycle/energy numbers come from the ai8x-synthesis report once ported.
