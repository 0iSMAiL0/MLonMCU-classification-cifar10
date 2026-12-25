# Energy estimates — sources & method (READ BEFORE QUOTING)

**No measured energy.** Neither board here exposes a power-measurement rail
(MAX78000FTHR has no current-sense; Coral Dev Board Micro likewise). Every energy
number is an **ESTIMATE = datasheet typical active power × measured latency**.
Latency IS measured (on-board); power is datasheet-typical. Treat as order-of-
magnitude, not lab-measured.

## MAX78000 (CNN accelerator) — power source
- Source: **Maxim/Analog Devices MAX78000 datasheet** + the MAX78000 AI white-
  paper / "Cube of energy" application material (analog.com).
- The headline datasheet figure: the CNN accelerator performs an inference of a
  representative CNN at **~0.5 mJ** (e.g. the published keyword-spotting / face
  examples cite hundreds of µJ per inference). Active CNN power during inference
  is on the order of a **few tens of mW** at 50 MHz PCLK.
- Estimate used here: **P_CNN ≈ 30 mW** (active, CNN engine @50 MHz, typical).
  Energy_per_inf = 30 mW × latency. This lands the larger nets in the
  hundreds-of-µJ range, consistent with Maxim's published per-inference energy.
- Caveat: real per-inference energy depends on layer mix / data movement; the
  datasheet's own examples vary. 30 mW is a single representative active figure.

## Coral Edge TPU (Dev Board Micro) — power source
- Source: **Google Coral datasheets / docs** (coral.ai). The Edge TPU ASIC is
  commonly cited at **~2 W at peak** and an efficiency of **~2 TOPS/W**, i.e.
  ~4 TOPS at ~2 W. During short CIFAR inferences it is not at sustained peak.
- Estimate used here: **P_TPU ≈ 2.0 W** active during inference (conservative,
  peak-ish). Energy_per_inf = 2.0 W × latency. (A 'typical' ~0.5–1 W would scale
  the Coral energy down 2–4×; we use the datasheet peak as the labeled estimate.)
- Caveat: Coral's fixed per-inference overhead means tiny models spend most of
  their ~700 µs floor on non-compute work, so their J/MAC looks worse.

## Derived metrics (these ARE rigorous — from measured latency + known clock)
- **GMAC/s** (throughput) = MACs / latency_seconds.
- **MACs/cycle** = MACs / (latency_seconds × clock_Hz).
  - MAX78000 CNN clock = 50 MHz (PCLK; documented + what we set).
  - Coral Edge TPU core clock = **250 MHz** — VERIFIED, not assumed: coralmicro
    `OpenDevice()` defaults to `PerformanceMode::kHigh` (edgetpu_manager.h:118),
    and kHigh sets the GCB (TPU core) clock to 250 MHz (edgetpu_driver.cc). Our
    apps call OpenDevice() with no arg. (kMax would be 500 MHz; we don't use it.)
    NOTE: a TPU "cycle" is fuzzy (systolic array, not a scalar core), so Coral
    MACs/cycle is an *effective* figure; GMAC/s needs no clock and is preferred.
- **MACs/J** (energy efficiency) = MACs / energy_per_inf  (uses the ESTIMATED
  power above → itself an estimate).

## What to say on a slide
"Energy is a datasheet-based estimate (P_active × measured latency), not measured
— the boards have no power rail. MAX78000 ≈ 30 mW active CNN; Coral Edge TPU ≈
2 W active. Latency and throughput (GMAC/s, MACs/cycle) are measured/derived."
