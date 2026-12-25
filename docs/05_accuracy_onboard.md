# On-board CIFAR-10 evaluation (measured accuracy + latency)

Streams real CIFAR-10 **test** images to the MAX78000FTHR over UART, classifies
each on the CNN accelerator, and reports **measured-on-hardware** accuracy,
latency, per-class accuracy, and the confusion matrix — for every model. This is
how we get final results that don't depend on camera framing, and it directly
checks whether **4-bit `common`** is actually accurate.

## Why this exists
The live camera showed flat, tie-prone outputs on 4-bit `common` (e.g. several
classes at 6.25%/12.5% = 1/16, 2/16 — coarse 4-bit softmax on *off-distribution*
webcam input). Feeding real in-distribution CIFAR test images settles the
question: argmax on real logits is decisive.

## Reference accuracy (software, from QAT training logs)
The board numbers should land within ~1% of these (same quantized weights):

| model        | weights | QAT Top-1 | params  |
|--------------|---------|-----------|---------|
| common       | 8-bit   | **88.74%**| 287,840 |
| common       | 4-bit   | **87.96%**| 287,840 |
| fast         | 8-bit   | 82.16%    |  94,304 |
| tiny         | 8-bit   | 76.52%    |  24,112 |

→ **4-bit `common` is only 0.8% below 8-bit** — not degraded. If the board
measures ~87–88% for `common_4bit`, the model is fine and the camera ties were
just the domain gap + coarse 4-bit softmax.

## Pieces
- **Firmware:** `~/eclipse-workspace/maxvgg_{tiny,fast,common,common_4bit}_eval/`
  — same synthesized CNN as the matching `maxvgg_*` project, but the I/O is a
  binary UART loop instead of a baked sample (`main.c` is identical across all
  four; only `cnn.c`/`weights.h` differ).
- **Host:** `run_board_eval.py` — loads CIFAR-10 test set, encodes each image
  **exactly** as training did (`ai8x.normalize`, verified byte-identical to the
  synthesizer's `sampledata.h`), streams them, tallies results.

## Protocol (binary, little-endian)
```
host  -> board : 4096 bytes  = one image (1024 words, 0x00bbggrr, HWC 32x32)
board -> host  : 6 bytes     = [pred:u8][pad:u8][cnn_time_us:u32]
```
The firmware prints `EVAL_READY\n` once at boot, then goes fully binary.

## How to run
1. In Eclipse, **Build + Debug (flash)** one `*_eval` project, e.g.
   `maxvgg_common_4bit_eval`. Let it run (it sits waiting for images).
   *Close the Eclipse serial console* so it doesn't steal `/dev/ttyACM0`.
2. From the repository root:
   ```bash
   python max_tools/run_board_eval.py \
       --port /dev/ttyACM0 --model common_4bit --n 100 --balanced \
       --out results/max78000_board/common_4bit.json
   ```
   - `--n 100` images; `--balanced` = 10 per class (stratified, fairer small-N
     accuracy). Use `--n 1000 --balanced` for a tighter estimate (~6 min).
   - If it hangs at "Waiting for EVAL_READY", press the board **reset** button
     (the firmware re-emits the banner on boot).
3. Repeat per model (reflash the matching `*_eval`, rerun with `--model`).

## Output
Running accuracy every 20 images, then a final block: top-1 accuracy
(measured), latency mean/min/max + throughput, per-class accuracy, and a 10×10
confusion matrix (rows=true, cols=pred). Optional `--out` writes JSON.

## Notes
- ~100 images take a few seconds (UART transfer dominates: 4096 B/img at
  115200 ≈ 0.36 s/img; inference is µs). 1000 imgs ≈ 6 min.
- Latency reported is the on-chip `cnn_time` (same stopwatch as the standalone
  measurements: tiny 673 µs, fast 1248 µs, common 2630 µs) — so this also
  re-confirms latency across a large sample.
- Encoding is byte-identical to the model's synthesis input, so accuracy is the
  true quantized-model accuracy, not an approximation.
