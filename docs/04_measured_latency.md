# MAX78000 (FTHR) — measured on-device results + per-layer detail

Measured on the MAX78000FTHR via Eclipse/OpenOCD (the synthesized known-answer test prints
"Approximate inference time"). CNN accelerator clock = **PCLK = 50 MHz** (Arm core 100 MHz).
Classification verified correct on-chip (the built-in sample is a **cat / class 3**; dog/class 5
runner-up — classic cat↔dog confusion; all models agree).

## 1. Per-model measured results
MACs are from the synthesizer (`synthed_max/<model>/log.txt` → `SUMMARY OF OPS` → the **`macc`** value).

| model | bits | **measured latency** | MACs | throughput | MAC/cycle @50 MHz | weight mem |
|---|---|---|---|---|---|---|
| tiny | 8 | **673 µs** | 2,802,304 | 4.16 GMAC/s | 83 | 24 KB |
| fast | 8 | **1248 µs** | 10,323,200 | 8.27 GMAC/s | 165 | 92 KB |
| common | 4 | **2630 µs** | 38,634,752 | 14.69 GMAC/s | 294 | 141 KB |
| common | 8 | **2630 µs** | 38,634,752 | 14.69 GMAC/s | 294 | 282 KB |

**Key insight — latency is sub-linear in MACs.** `common` has **13.8× the MACs of `tiny` but is only
3.9× slower** → 3.5× more MAC-efficient. Small models under-utilize the 64-processor array (each
applies a full 3×3 kernel) and are dominated by fixed per-layer overhead (weight load, config);
large models amortize that overhead → effective throughput climbs 4.2 → 14.7 GMAC/s.
**4-bit vs 8-bit `common`: identical latency** (same compute) — 4-bit only halves *weight memory*.

## 2. Per-layer breakdown (exact MACs from synthesis + apportioned latency estimate)
*True per-layer **measured** latency is unavailable on the MAX78000 (`--one-shot` is MAX78002-only;
the accelerator runs all layers autonomously in one pass). The MAC split below is exact; the latency
column is the total measured time apportioned by MACs — a rough guide. Caveat: the first layer
(3-channel input) and other low-channel/high-resolution layers are **memory-bound** and run slower
per-MAC than this estimate (they don't fill the 64 PEs), so real latency skews toward them.*

**tiny (673 µs):**
| layer | op (in→out @res) | MACs | % | ~latency |
|---|---|---|---|---|
| 0 | conv 3→16 @32×32 | 442,368 | 16% | ~108 µs |
| 1 | maxpool+conv 16→32 @16×16 | 1,179,648 | 42% | ~283 µs |
| 2 | maxpool+conv 32→64 @8×8 | 1,179,648 | 42% | ~283 µs |
| 3 | gap+conv 64→10 (classifier) | 640 | ~0% | ~0 |

**fast (1248 µs):**
| layer | op | MACs | % | ~latency |
|---|---|---|---|---|
| 0 | conv 3→32 @32×32 | 884,736 | 8.6% | ~107 µs |
| 1 | maxpool+conv 32→64 @16×16 | 4,718,592 | 45.7% | ~571 µs |
| 2 | maxpool+conv 64→128 @8×8 | 4,718,592 | 45.7% | ~571 µs |
| 3 | classifier | 1,280 | ~0% | ~0 |

**common (2630 µs):**
| layer | op | MACs | % | ~latency |
|---|---|---|---|---|
| 0 | conv 3→32 @32×32 | 884,736 | 2.3% | ~60 µs |
| 1 | conv 32→32 @32×32 | 9,437,184 | 24.4% | ~642 µs |
| 2 | maxpool+conv 32→64 @16×16 | 4,718,592 | 12.2% | ~321 µs |
| 3 | conv 64→64 @16×16 | 9,437,184 | 24.4% | ~642 µs |
| 4 | maxpool+conv 64→128 @8×8 | 4,718,592 | 12.2% | ~321 µs |
| 5 | conv 128→128 @8×8 | 9,437,184 | 24.4% | ~642 µs |
| 6 | classifier | 1,280 | ~0% | ~0 |

→ In `common`, the **second conv of each stage** (1, 3, 5 — same-channel, at the stage's input
resolution) costs ~73% of the work. The classifier (1×1 after global-avg-pool) is essentially free.

## 3. What can / can't be measured on the MAX78000FTHR
- ✅ Total inference latency (measured), throughput, MAC/cycle (derived), per-layer MAC split (exact).
- ❌ Per-layer *measured* latency — `--one-shot` is MAX78002-only.
- ❌ 100 MHz CNN — MAX78000 CNN is capped at **PCLK 50 MHz** (PLL/`--max-speed` is MAX78002-only).
  A **down-clock** demo IS possible (CNNCLKDIV: 50 / 25 / 12.5 / 6.25 MHz) — latency scales ~×divider,
  power drops → a clean clock↔latency↔energy tradeoff slide.
- ❌ Energy/µJ — the FTHR has no power-monitor rail (the **EVKIT** does, via `--energy`); a USB power
  meter gives a rough *total board* draw only.
