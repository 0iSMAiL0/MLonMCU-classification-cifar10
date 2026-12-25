"""
efficiency_plot.py — cross-board energy-efficiency plots.

MACs/uJ and GMAC/s/W are the SAME quantity (MAC/J = (MAC/s)/W); we show the
energy-efficiency view (MACs per uJ) which is the most intuitive for "how much
compute per unit energy". Energy uses datasheet power (see ENERGY_ESTIMATES.md):
Coral ~2 W, MAX78000 CNN ~30 mW. Latency/MACs are measured.

Figures -> ./plots/ :
  efficiency_cross_board   tiny/fast/big: MACs/uJ on Coral vs MAX (the headline)
  efficiency_vs_latency    Pareto-style: x=latency y=MACs/uJ, all rows
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "plots"; OUT.mkdir(exist_ok=True)
PLAIN_C, SEP_C, MAX_C = "#1b6ca8", "#d1495b", "#edae49"


def load():
    return list(csv.DictReader(open(RESULTS / "model_summary.csv")))


def plot_cross_board(rows):
    nets = ["tiny", "fast", "big"]
    cor = {r["model"]: float(r["macs_per_uj"]) for r in rows if r["model"] in nets}
    mx = {r["model"].replace("_MAX", ""): float(r["macs_per_uj"])
          for r in rows if r["model"].endswith("_MAX")}
    x = range(len(nets)); w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 5))
    b1 = ax.bar([i - w/2 for i in x], [cor[n] for n in nets], w,
                label="Coral Edge TPU (~2 W)", color=PLAIN_C)
    b2 = ax.bar([i + w/2 for i in x], [mx[n] for n in nets], w,
                label="MAX78000 CNN (~30 mW)", color=MAX_C)
    ax.set_yscale("log")
    ax.set_xticks(list(x)); ax.set_xticklabels(nets)
    ax.set_ylabel("energy efficiency — MACs per µJ (log, higher=better)")
    ax.set_title("Energy efficiency, same net, two accelerators\n(datasheet-power estimate)")
    for i, n in enumerate(nets):
        ax.text(i, max(cor[n], mx[n]) * 1.3, f"{mx[n]/cor[n]:.0f}×",
                ha="center", fontsize=9, color="gray")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "efficiency_cross_board.png", dpi=140)
    plt.close(fig); print("  efficiency_cross_board.png")


def plot_eff_vs_latency(rows):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for r in rows:
        lat = float(r["lat_best_us"]); eff = float(r["macs_per_uj"])
        if r["board"] == "MAX78000":
            c, mk = MAX_C, "s"
        else:
            c = SEP_C if r["family"] == "separable" else PLAIN_C; mk = "o"
        ax.scatter(lat, eff, c=c, marker=mk, s=80, edgecolors="k", linewidths=0.4, zorder=3)
        ax.annotate(r["model"].replace("_MAX", " (MAX)"), (lat, eff),
                    fontsize=7, xytext=(5, 3), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_xlabel("inference latency (µs, lower=better)")
    ax.set_ylabel("energy efficiency — MACs/µJ (log, higher=better)")
    ax.set_title("Latency vs energy efficiency — all models\n(top-left = fast AND efficient)")
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor=PLAIN_C, markersize=9, label='Coral plain'),
           Line2D([0], [0], marker='o', color='w', markerfacecolor=SEP_C, markersize=9, label='Coral separable'),
           Line2D([0], [0], marker='s', color='w', markerfacecolor=MAX_C, markersize=9, label='MAX78000')]
    ax.legend(handles=leg); ax.grid(alpha=0.3, zorder=0)
    fig.tight_layout(); fig.savefig(OUT / "efficiency_vs_latency.png", dpi=140)
    plt.close(fig); print("  efficiency_vs_latency.png")


def main():
    rows = load()
    plot_cross_board(rows)
    plot_eff_vs_latency(rows)
    print(f"\nplots in {OUT}")


if __name__ == "__main__":
    main()
