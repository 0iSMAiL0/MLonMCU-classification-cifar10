"""
coral_plots.py — presentation plots for the deployed/measured models.

MAIN plots (./plots/) include ONLY models actually deployed + measured on a
board, using the display names from model_registry.py:
  Coral: tiny, fast, big, large, separable_small/medium/large
  MAX78000: tiny, fast, big(4bit), big(8bit)
KD and other models go to ./plots_extra/ via coral_plots_extra (not here).

Reads:
  results/coral_board/<oldkey>.json (measured Coral board acc + latency)
  models/coral/results.json          (model metadata: params, MMAC, host int8)
  results/training_history/          (training curves)
Sources for MMAC/OPs/latency are documented in model_registry.py.
"""
import csv
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
from model_registry import (CORAL_RENAME, FAMILY, MAIN_CORAL, MAX_MEASURED,
                            MAX_TO_DISPLAY)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BOARD = RESULTS / "coral_board"
META = json.loads((ROOT / "models" / "coral" / "results.json").read_text())
HIST = RESULTS / "training_history"
OUT = RESULTS / "plots"
OUT.mkdir(exist_ok=True)

SEP_COLOR, PLAIN_COLOR = "#d1495b", "#1b6ca8"
MAX_COLOR = "#edae49"


def load_coral():
    """display_name -> dict(mmac, host, acc, lat, family) for MAIN models only."""
    rev = {v: k for k, v in CORAL_RENAME.items()}   # display -> oldkey
    rows = {}
    for disp in MAIN_CORAL:
        oldkey = rev[disp]
        jf = BOARD / f"{oldkey}.json"
        if not jf.exists():
            print(f"  [skip] no board result for {disp} ({oldkey})")
            continue
        b = json.loads(jf.read_text())
        m = META.get(oldkey, {})
        rows[disp] = dict(mmac=m.get("mmac"), host=m.get("int8_acc"),
                          acc=b["accuracy"], lat=b["latency_best_us"],
                          family=FAMILY[disp])
    return rows


def plot_latency_vs_mmac(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for fam, color, lab in [("separable", SEP_COLOR, "depthwise-separable"),
                            ("plain", PLAIN_COLOR, "plain conv (VGG)")]:
        pts = [(r["mmac"], r["lat"], n) for n, r in rows.items() if r["family"] == fam]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=100, c=color,
                   label=lab, zorder=3)
        for mmac, lat, name in pts:
            ax.annotate(name, (mmac, lat), fontsize=7.5,
                        xytext=(5, 4), textcoords="offset points")
    floor = min(r["lat"] for r in rows.values())
    ax.axhline(floor, ls="--", c="gray", lw=1)
    ax.text(rows["separable_small"]["mmac"], floor + 25,
            f"~{floor} µs fixed-overhead floor", fontsize=8, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("MMAC (log scale)")
    ax.set_ylabel("Edge TPU latency (µs, steady-state)")
    ax.set_title("Coral Edge TPU: latency driven by op TYPE + fixed overhead,\nnot by MMAC")
    ax.legend(); ax.grid(alpha=0.3, zorder=0)
    fig.tight_layout(); fig.savefig(OUT / "coral_latency_vs_mmac.png", dpi=140)
    plt.close(fig); print("  coral_latency_vs_mmac.png")


def plot_acc_vs_mmac(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for fam, color, lab in [("separable", SEP_COLOR, "depthwise-separable"),
                            ("plain", PLAIN_COLOR, "plain conv (VGG)")]:
        pts = [(r["mmac"], r["acc"] * 100, n) for n, r in rows.items() if r["family"] == fam]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=100, c=color, label=lab, zorder=3)
        for mmac, acc, name in pts:
            ax.annotate(name, (mmac, acc), fontsize=7.5, xytext=(5, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("MMAC (log scale)"); ax.set_ylabel("board accuracy (%)")
    ax.set_title("Coral: accuracy vs compute (2000-image on-board eval)")
    ax.legend(); ax.grid(alpha=0.3, zorder=0)
    fig.tight_layout(); fig.savefig(OUT / "coral_acc_vs_mmac.png", dpi=140)
    plt.close(fig); print("  coral_acc_vs_mmac.png")


def plot_cross_board(rows):
    """Same nets on BOTH boards: tiny, fast, big. Grouped latency bars."""
    pairs = []  # (display, coral_lat, max_lat, max_bits_label)
    for disp in ("tiny", "fast", "big"):
        if disp not in rows:
            continue
        # MAX 'big' shown at 8bit (same latency as 4bit)
        max_key = "big_8bit" if disp == "big" else disp
        pairs.append((disp, rows[disp]["lat"], MAX_MEASURED[max_key]["lat_us"]))
    labels = [p[0] for p in pairs]
    coral = [p[1] for p in pairs]; maxv = [p[2] for p in pairs]
    x = range(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.bar([i - w/2 for i in x], coral, w, label="Coral Edge TPU", color=PLAIN_COLOR)
    ax.bar([i + w/2 for i in x], maxv, w, label="MAX78000 (CNN @50 MHz)", color=MAX_COLOR)
    for i, v in enumerate(coral): ax.text(i - w/2, v + 25, str(v), ha="center", fontsize=8)
    for i, v in enumerate(maxv): ax.text(i + w/2, v + 25, str(v), ha="center", fontsize=8)
    for i, (_, c, m) in enumerate(pairs):
        ax.text(i, max(c, m) + 130, f"{m/c:.1f}x", ha="center", fontsize=8, color="gray")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("inference latency (µs)")
    ax.set_title("Same net, two accelerators (measured on-board)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "cross_board_latency.png", dpi=140)
    plt.close(fig); print("  cross_board_latency.png")


def plot_training_curves():
    rev = {v: k for k, v in CORAL_RENAME.items()}
    fig, ax = plt.subplots(figsize=(8, 5))
    for disp in MAIN_CORAL:
        f = HIST / f"{rev[disp]}_history.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(open(f)))
        ep = [int(r["epoch"]) for r in rows]
        va = [float(r["val_accuracy"]) * 100 for r in rows]
        c = SEP_COLOR if FAMILY[disp] == "separable" else PLAIN_COLOR
        ax.plot(ep, va, lw=1.2, label=disp,
                ls="--" if FAMILY[disp] == "separable" else "-", color=c, alpha=0.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("val accuracy (%)")
    ax.set_title("Coral models — validation accuracy over training (150 ep)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "coral_training_curves.png", dpi=140)
    plt.close(fig); print("  coral_training_curves.png")


def write_table(rows):
    """Master CSV table for the slides."""
    out = OUT / "coral_main_table.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "MMAC", "host_int8_acc", "board_acc",
                    "latency_best_us", "inf_per_s"])
        for disp in MAIN_CORAL:
            if disp not in rows:
                continue
            r = rows[disp]
            w.writerow([disp, r["family"], r["mmac"], r["host"], r["acc"],
                        r["lat"], round(1e6 / r["lat"])])
    print(f"  coral_main_table.csv")


def main():
    rows = load_coral()
    plot_latency_vs_mmac(rows)
    plot_acc_vs_mmac(rows)
    plot_cross_board(rows)
    plot_training_curves()
    write_table(rows)
    print(f"\nmain plots in {OUT}")


if __name__ == "__main__":
    main()