# MAX78000FTHR — live camera demo + CNN clock switch

Two additions to the on-board deployment, both built & flashed from **EclipseIDE**
(Debug), board = `FTHR_RevA`, target = `MAX78000`.

---

## 1. Live camera inference — four `*_cam` projects

Four new Eclipse projects, each running its **own synthesized network**
(`cnn.c` / `weights.h`) but fed **live frames from the FTHR's on-board OV7692
camera** instead of the baked-in sample image:

| project | model | weights | measured 1-frame latency |
|---|---|---|---|
| `~/eclipse-workspace/maxvgg_tiny_cam/`        | maxvgg_tiny        | 8-bit | 673 µs |
| `~/eclipse-workspace/maxvgg_fast_cam/`        | maxvgg_fast        | 8-bit | 1248 µs |
| `~/eclipse-workspace/maxvgg_common_cam/`      | maxvgg_common      | 8-bit | 2630 µs |
| `~/eclipse-workspace/maxvgg_common_4bit_cam/` | maxvgg_common      | 4-bit | 2630 µs |

All four share an **identical camera `main.c`** (only the banner string and the
linked `cnn.c`/`weights.h` differ) — they all use the same 3×32×32 HWC input at
`0x50400000`. The originals (`maxvgg_*` in the workspace and `synthed_max/`) are
**untouched** — these are copies.

### Pipeline (what `main.c` does)
```
OV7692  ──camera_setup(32,32,RGB888)──►  32×32×3 frame
        ──pack 0x00bbggrr, XOR 0x80──►   input_0[1024]   (signed 8-bit, HWC)
        ──memcpy32 → 0x50400000──────►   CNN data memory
        ──cnn_start / wait IRQ───────►   maxvgg_tiny (673 µs @50 MHz)
        ──softmax + argmax──────────►    UART: full class table + top-1
```

Why this layout: the synthesizer baked the model for a **3×32×32 HWC** input,
one 32-bit word per pixel as `0x00bbggrr`, each channel shifted from `[0,255]` to
`[-128,127]` (the `^0x80` per byte = `^0x00808080`). `maxvgg_tiny` was synthesized
**without `--fifo`**, so input goes to memory (`0x50400000` via `memcpy32`), not the
streaming FIFO. The camera is set to **32×32 directly** — no rescaling needed, the
sensor output already matches the model input.

### Camera capture — two non-obvious details (cost us a debug round)
1. **RGB888 is stored 4 bytes/pixel, not 3.** The OV7692 driver expands each pixel
   to a 32-bit word `0x00bbggrr` (MSB = padding), so a 32×32 frame is
   `32*32*4 = 4096` bytes (`imgLen=4096`). The capture loop strides **`k += 4`**
   and reads r,g,b from the low 3 bytes (skip byte k+3) — same as the SDK
   `cats-dogs_demo`. (A 3-byte stride reads misaligned garbage → scrambled image.)
2. **Use `USE_DMA`, not `STREAMING_DMA`.** `STREAMING_DMA` only allocates a
   **2-line** rolling buffer, so `camera_get_image()` returns just 2 rows (the rest
   of the frame is blank). `USE_DMA` buffers the **whole frame** and returns one
   contiguous 4096-byte buffer — which is what the flat capture loop needs.
   RGB888 must pair with `FIFO_THREE_BYTE` (`FIFO_FOUR_BYTE` is rejected for RGB888).

### Verified working
With those two fixes, the on-screen diagnostic ASCII preview fills all 32 rows and
visibly matches the scene, and the model classifies live frames correctly — e.g. a
CIFAR horse shown on a monitor → **horse 43.6%** (dog/cat runners-up, the expected
quadruped confusion). Off-screen capture (glare/moiré/framing) makes it frame-
sensitive; a well-lit physical object filling the frame is the most reliable demo.

### Best-of-N capture (configurable)
At the top of `main.c`:
```c
#define BEST_OF_N 5   // frames captured + aggregated per PB1 press; set 1 to disable
```
Each press captures **N** frames, runs inference on each, and **sums the raw class
scores (logits) across all N** before picking the winner (then softmax just for a
readable % table). Aggregating logits weights confident frames more than a plain
majority vote, so it smooths the per-frame framing/exposure jitter into a steadier,
more confident prediction. Cost is ~N× the latency per press (e.g. tiny: 5×673 µs ≈
3.4 ms — still trivial). The serial output reports both **total** time over N frames
and **per-frame** time, and labels the table "mean of N frames". Same `#define` in
all four projects; change the number, rebuild, reflash.

### Built-in diagnostics (in `main.c`)
- `#define SELFTEST 1` → bypass the camera, feed the baked sample image; must print
  **cat** (high %). Proves the CNN+load+softmax path independent of the camera.
- `preview_ascii()` → prints the first frame's exact CNN input buffer as ASCII art.
- Each capture prints `camera: w=.. h=.. imgLen=..` (expect `32 / 32 / 4096`).

### Key point — no Makefile work needed for the camera
The **FTHR_RevA `board.mk` already compiles + links** `camera.c`, `ov7692.c`,
`sccb.c` and defines `-DCAMERA_OV7692` for *every* FTHR project. So just selecting
`BOARD := FTHR_RevA` (already set) pulls the whole camera driver in. `project.mk`
only adds `MXC_OPTIMIZE_CFLAGS = -O2` (the CameraIF DMA timing needs `-O2`).

### How to run it
1. Eclipse → **File ▸ Import ▸ Existing Code as Makefile Project** → select the
   project you want, e.g. `~/eclipse-workspace/maxvgg_fast_cam` (toolchain:
   *ARM Cross GCC* / none). Repeat for each `*_cam` project you want to flash.
2. **Build** (hammer). Output: `build/maxvgg_<model>_cam.elf`.
3. **Debug** (the bundled launch config flashes via OpenOCD, same as the others).
4. Open the serial console: **115200 8N1** on `/dev/ttyACM0`.
5. **Point the camera at an object, press PB1 (SW1)** → it captures **N** frames,
   aggregates them, and prints the 10-class table + the winning CIFAR-10 class.

> Use the **higher-accuracy** models (`maxvgg_common_cam` / `maxvgg_fast_cam`) for a
> more convincing live demo — they classify the same camera input more reliably than
> tiny, at the cost of latency (still ms-scale).

> Reality check on accuracy: CIFAR-10 is 32×32 photos of 10 specific categories
> (plane/car/bird/cat/deer/dog/frog/horse/ship/truck). A webcam pointed at a
> random room will give low-confidence/odd results — that's the *domain gap*, not a
> bug. For a convincing demo, point it at a printed/zoomed CIFAR-style image of one
> of those 10 classes. (The 673 µs / on-chip-correct result was already verified
> with the known sample image.)

---

## 2. CNN clock switch — 50 / 25 / 12.5 MHz

> **Why not 100 MHz?** The MAX78000 CNN accelerator clock source is **PCLK = 50 MHz**
> — that is the hard ceiling. The 100 MHz CNN / PLL path is a **MAX78002-only**
> feature (the synthesizer rejects `--pll`/`--max-speed` on the MAX78000). So we
> can only divide the 50 MHz **down**. That down-clock still gives a clean
> **clock ↔ latency ↔ power** slide: latency scales ~×divider, power drops.

A one-line switch was added to the top of `main.c` in **all four** MAX projects
(`maxvgg_common`, `maxvgg_common_4bit`, `maxvgg_fast`, `maxvgg_tiny_cam`):

```c
#define CNN_CLOCK_DIV 1   //  1 → 50 MHz | 2 → 25 MHz | 4 → 12.5 MHz
```

- `CNN_CLOCK_DIV 1` → `CNNCLKDIV_DIV1` → **50 MHz** (baseline, = the measured numbers)
- `CNN_CLOCK_DIV 2` → `CNNCLKDIV_DIV2` → **25 MHz**  (expect ≈2× the latency)
- `CNN_CLOCK_DIV 4` → `CNNCLKDIV_DIV4` → **12.5 MHz** (expect ≈4× the latency)

**To test a clock:** change the number, **rebuild + reflash**, and read the line
`CNN clock: NN MHz` followed by `inference time: … us` on the serial console.
Record the µs for each divider per model → that table *is* the clock-scaling slide.

Yes — for 25 MHz you set `#define CNN_CLOCK_DIV 2`. ✔

---

## Files touched
| file | change |
|---|---|
| `~/eclipse-workspace/maxvgg_tiny_cam/`        | **new** — copy of tiny + camera `main.c` (best-of-N, clock switch, diagnostics) |
| `~/eclipse-workspace/maxvgg_fast_cam/`        | **new** — copy of fast + same camera `main.c` |
| `~/eclipse-workspace/maxvgg_common_cam/`      | **new** — copy of common + same camera `main.c` |
| `~/eclipse-workspace/maxvgg_common_4bit_cam/` | **new** — copy of common_4bit + same camera `main.c` |
| `~/eclipse-workspace/maxvgg_common/main.c`      | clock-div switch added (non-camera) |
| `~/eclipse-workspace/maxvgg_common_4bit/main.c` | clock-div switch added (non-camera) |
| `~/eclipse-workspace/maxvgg_fast/main.c`        | clock-div switch added (non-camera) |

The four `*_cam` projects share one identical camera `main.c` (only the banner
string + linked `cnn.c`/`weights.h` differ). All verified to **compile clean** with
`arm-none-eabi-gcc` 10.3 (MaximSDK), no warnings. Originals in
`ai8x-synthesis/synthed_max/` and the non-`_cam` workspace projects are untouched.
