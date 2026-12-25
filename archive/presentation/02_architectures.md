# The architectures, and the deployment choice

## The progression (how we *arrived* at the model)
1. **A0 baseline** — plain 2-conv CNN with a `Flatten → Dense(128)` head. 96 % of
   its 546K params live in that one Dense, and the head needs 4096 FC inputs →
   **illegal on the MAX78000** (FC ≤ 1024). *Lesson: the dense head, not the
   convs, is what makes naive CNNs big and un-deployable.*
2. **A1 / B-series** — 3 VGG stages (32→64→128), one 3×3 conv each, with a
   **Global-Average-Pool head** (sends only 128 numbers to the classifier → 95K
   params). The B-series flips **one training knob at a time** (BN, dropout, aug,
   L1/L2, optimizer, pool type) to isolate each technique.
3. **C-series (capacity search)** — wider / deeper / wide+deep / Flatten-head
   (legal vs illegal) / more stages. "Architecture search by hand." **Depth beat
   width.**
4. **F1** — the C-series winner (deeper VGG `[32,64,128]×2`) trained long with SGD
   → 90.4 % INT8. **This is the deployed common model.**

## Why VGG-style, not a famous architecture
- **ResNet (F2):** we *tested* a MAX-legal residual variant. It scored **90.7 %
  vs F1's 90.6 %** — no meaningful gain (within run-to-run noise). So we keep the
  simpler net we built ourselves rather than adopt skip connections. Good talking
  point: *"we even tried residuals; they didn't beat our tuned VGG at this scale."*
- **MobileNet (F4):** depthwise-separable convs reach ~90 % at **0.9 MMAC** (≈40×
  cheaper) — but the **MAX78000 can't run depthwise conv**, so it's Coral-only.

→ The deployed MAX78000 model is a **self-derived VGG-style CNN**, defensible as
*arrived-at*, not copied.

## The deployed size ladder (MAX78000, ai8x)
Same VGG recipe, three capacities — to show the latency/accuracy/memory trade-off:

| model  | layers (conv stages)                  | params  | MMAC | weight 8-bit |
|--------|---------------------------------------|--------:|-----:|-------------:|
| tiny   | 3→16, 16→32, 32→64  (1 conv/stage)    |  24,112 | 2.8  |  24 KB |
| fast   | 3→32, 32→64, 64→128 (1 conv/stage)    |  94,304 | 10.3 |  92 KB |
| common | adds a 2nd conv per stage (deeper)    | 287,840 | 38.6 | 282 KB |

All layers are MAX78000-legal: **3×3 stride-1 convs, ReLU, BN (folded at quant),
2×2 max-pool, global-avg-pool, FC ≤ 1024**. `common` is shipped in both **8-bit**
and **4-bit** weights (same architecture; 4-bit halves weight memory).

## Constraints that shaped every choice (MAX78000)
- Weight memory **442 KB** (1/2/4/8-bit) — the hard size ceiling (why the ladder).
- Conv **3×3 / 1×1 stride-1 only**, ReLU/Abs only, **no depthwise**, FC ≤ 1024,
  ≤ 32 layers, power-of-2-shift requantization.
- CNN clock capped at **PCLK = 50 MHz** (100 MHz / PLL is MAX78002-only).

See `data/host_ablations.csv` for the full per-experiment table and
`plots/accuracy_vs_size.png` for the accuracy/size landscape with the
MAX78000-legal models highlighted.