"""
cpu_vs_accel_plot.py — MAX78000 CNN accelerator vs Cortex-M4 (CMSIS-NN) only.

Measured (docs/06_cpu_vs_accelerator.md): same quantized nets run
(a) on the dedicated CNN accelerator @50 MHz vs (b) entirely in software on the
M4 core @100 MHz via Arm CMSIS-NN q7 kernels. Both timed with the same HW
stopwatch (MXC_TMR_SW). Display name 'big' = the MAX 'common' net.

Outputs -> ./plots/ :
  max_cpu_vs_accel  — grouped log bars (latency) + speedup labels
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "plots"; OUT.mkdir(exist_ok=True)

# model (display) -> (accelerator_us, m4_cpu_us)  [measured]
DATA = {
    "tiny": (673, 83_845),
    "fast": (1248, 268_451),
    "big":  (2630, 930_005),   # MAX 'common', 8-bit
}
ACCEL_C, CPU_C = "#1b6ca8", "#9b2226"


def main():
    nets = list(DATA)
    accel_ms = [DATA[n][0] / 1000 for n in nets]
    cpu_ms = [DATA[n][1] / 1000 for n in nets]
    speedup = [DATA[n][1] / DATA[n][0] for n in nets]

    x = range(len(nets)); w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.bar([i - w/2 for i in x], accel_ms, w, label="CNN accelerator @50 MHz", color=ACCEL_C)
    ax.bar([i + w/2 for i in x], cpu_ms, w, label="Cortex-M4 only @100 MHz (CMSIS-NN)", color=CPU_C)
    ax.set_yscale("log")
    ax.set_xticks(list(x)); ax.set_xticklabels(nets)
    ax.set_ylabel("inference latency (ms, log scale)")
    ax.set_title("MAX78000: dedicated CNN accelerator vs CPU-only inference\n(same quantized net, measured on-board)")

    # value + speedup labels
    for i, n in enumerate(nets):
        ax.text(i - w/2, accel_ms[i] * 1.15, f"{accel_ms[i]:.2f} ms", ha="center", fontsize=7.5)
        ax.text(i + w/2, cpu_ms[i] * 1.15, f"{cpu_ms[i]:.0f} ms", ha="center", fontsize=7.5)
        ax.text(i, cpu_ms[i] * 2.2, f"{speedup[i]:.0f}× faster", ha="center",
                fontsize=9, color="gray", fontweight="bold")

    ax.set_ylim(0.3, cpu_ms[-1] * 6)
    ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "max_cpu_vs_accel.png", dpi=140)
    plt.close(fig); print("  max_cpu_vs_accel.png")


if __name__ == "__main__":
    main()
