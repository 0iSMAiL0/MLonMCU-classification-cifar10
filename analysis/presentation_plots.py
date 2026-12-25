"""
presentation_plots.py — the full presentation plot set requested.

Outputs to ./plots/ :
  1. acc_vs_latency_bubble   — 7 Coral + 3 MAX, x=latency y=acc, dot size=MMAC
  2. acc_vs_memory           — 7 Coral, x=int8 size(KB) y=acc
  3. kd_curves_<pair>        — train+val acc/epoch, with vs without KD
                               (separable_small vs KD1, fast vs KD2)
  4. curves_big_large_sepmed_seplarge — train+val acc/epoch for those 4
  5. confusion_<model>       — big, separable_medium, tiny, fast, separable_small
  6. energy_bar / macs_per_uj — energy + efficiency (datasheet estimate)

Data: results/coral_board/*.json, models/coral/results.json, history CSVs,
results/model_summary.csv, MAX from model_registry/MAX measured.
"""
import csv
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
from model_registry import CORAL_RENAME, FAMILY, MAIN_CORAL

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BOARD = RESULTS / "coral_board"
META = json.loads((ROOT / "models" / "coral" / "results.json").read_text())
HIST = RESULTS / "training_history"
OUT = RESULTS / "plots"
OUT.mkdir(exist_ok=True)
REV = {v: k for k, v in CORAL_RENAME.items()}

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
SEP_C, PLAIN_C, MAX_C = "#d1495b", "#1b6ca8", "#edae49"

# MAX measured (docs/04_measured_latency.md + results/max78000_board)
MAX = {  # net: (mmac, lat_us, board_acc)
    "tiny": (2.80, 673, 0.7652),
    "fast": (10.32, 1248, 0.8216),
    "big":  (38.63, 2630, 0.8874),
}


def coral_rows():
    rows = {}
    for disp in MAIN_CORAL:
        ok = REV[disp]; m = META[ok]
        b = json.loads((BOARD / f"{ok}.json").read_text())
        rows[disp] = dict(mmac=m["mmac"], size_kb=m["tflite_kb"],
                          acc=b["accuracy"], lat=b["latency_best_us"],
                          fam=FAMILY[disp], conf=b.get("confusion"))
    return rows


def load_hist(disp_or_key):
    f = HIST / f"{REV.get(disp_or_key, disp_or_key)}_history.csv"
    if not f.exists():
        f = HIST / f"{disp_or_key}_history.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    return dict(
        ep=[int(r["epoch"]) for r in rows],
        ta=[float(r["accuracy"]) * 100 for r in rows],
        va=[float(r["val_accuracy"]) * 100 for r in rows])


# ---------------------------------------------------------------- 1. bubble
def plot_acc_vs_latency_bubble(rows):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    # scale MMAC -> marker area
    def area(mmac): return 40 + mmac * 6
    for disp, r in rows.items():
        c = SEP_C if r["fam"] == "separable" else PLAIN_C
        ax.scatter(r["lat"], r["acc"] * 100, s=area(r["mmac"]), c=c, alpha=0.75,
                   edgecolors="k", linewidths=0.5, zorder=3)
        ax.annotate(disp, (r["lat"], r["acc"] * 100), fontsize=7.5,
                    xytext=(6, 4), textcoords="offset points")
    for net, (mmac, lat, acc) in MAX.items():
        ax.scatter(lat, acc * 100, s=area(mmac), c=MAX_C, alpha=0.85,
                   edgecolors="k", linewidths=0.5, marker="s", zorder=3)
        ax.annotate(f"{net} (MAX)", (lat, acc * 100), fontsize=7.5,
                    xytext=(6, -10), textcoords="offset points")
    # legend proxies
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor=PLAIN_C, markersize=10, label='Coral plain'),
           Line2D([0], [0], marker='o', color='w', markerfacecolor=SEP_C, markersize=10, label='Coral separable'),
           Line2D([0], [0], marker='s', color='w', markerfacecolor=MAX_C, markersize=10, label='MAX78000')]
    ax.legend(handles=leg, loc="lower right")
    ax.set_xlabel("inference latency (µs, on-board, lower=better)")
    ax.set_ylabel("board accuracy (%)")
    ax.set_title("Accuracy vs latency — all models (dot size ∝ MMAC)")
    ax.grid(alpha=0.3, zorder=0)
    fig.tight_layout(); fig.savefig(OUT / "acc_vs_latency_bubble.png", dpi=140)
    plt.close(fig); print("  acc_vs_latency_bubble.png")


# ---------------------------------------------------------------- 2. acc vs memory
def plot_acc_vs_memory(rows):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for fam, c, lab in [("separable", SEP_C, "separable"), ("plain", PLAIN_C, "plain")]:
        pts = [(r["size_kb"], r["acc"] * 100, n) for n, r in rows.items() if r["fam"] == fam]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=90, c=c, label=lab, zorder=3)
        for kb, acc, n in pts:
            ax.annotate(n, (kb, acc), fontsize=7.5, xytext=(5, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("INT8 model size (KB, log)")
    ax.set_ylabel("board accuracy (%)")
    ax.set_title("Accuracy vs model size (Coral INT8)")
    ax.legend(); ax.grid(alpha=0.3, zorder=0)
    fig.tight_layout(); fig.savefig(OUT / "acc_vs_memory.png", dpi=140)
    plt.close(fig); print("  acc_vs_memory.png")


# ---------------------------------------------------------------- 3. KD curves
def plot_kd_pair(disp_base, kd_key, title):
    base = load_hist(disp_base)
    kd = load_hist(kd_key)
    if not base or not kd:
        print(f"  [skip] KD pair {disp_base}/{kd_key} missing"); return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(base["ep"], base["ta"], color=PLAIN_C, ls=":", lw=1, label="no-KD train")
    ax.plot(base["ep"], base["va"], color=PLAIN_C, lw=1.6, label="no-KD val")
    ax.plot(kd["ep"], kd["ta"], color=SEP_C, ls=":", lw=1, label="KD train")
    ax.plot(kd["ep"], kd["va"], color=SEP_C, lw=1.6, label="KD val")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)")
    ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    name = f"kd_curves_{disp_base}.png"
    fig.savefig(OUT / name, dpi=140); plt.close(fig); print(f"  {name}")


# ---------------------------------------------------------------- 4. curves for 4
def plot_curves_four():
    want = ["big", "large", "separable_medium", "separable_large"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for disp in want:
        h = load_hist(disp)
        if not h:
            print(f"  [skip] no history {disp}"); continue
        c = SEP_C if FAMILY[disp] == "separable" else PLAIN_C
        ls = "--" if FAMILY[disp] == "separable" else "-"
        ax.plot(h["ep"], h["va"], color=c, ls=ls, lw=1.5, label=f"{disp} val")
        ax.plot(h["ep"], h["ta"], color=c, ls=ls, lw=0.7, alpha=0.5)
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)  (bold=val, faint=train)")
    ax.set_title("Training curves — big, large, separable_medium, separable_large")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "curves_big_large_sepmed_seplarge.png", dpi=140)
    plt.close(fig); print("  curves_big_large_sepmed_seplarge.png")


# ---------------------------------------------------------------- 5. confusion
def plot_confusion(disp, rows):
    conf = rows[disp]["conf"]
    if not conf:
        print(f"  [skip] no confusion for {disp}"); return
    conf = np.array(conf, dtype=float)
    norm = conf / conf.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(CLASSES, fontsize=7)
    for i in range(10):
        for j in range(10):
            v = norm[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="white" if v > 50 else "black", fontsize=6)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    acc = np.trace(conf) / conf.sum() * 100
    ax.set_title(f"Confusion — {disp} ({acc:.1f}% on 2000 imgs)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="% of true class")
    fig.tight_layout(); fig.savefig(OUT / f"confusion_{disp}.png", dpi=140)
    plt.close(fig); print(f"  confusion_{disp}.png")


# ---------------------------------------------------------------- 6. energy
def plot_energy():
    rows = list(csv.DictReader(open(RESULTS / "model_summary.csv")))
    coral = [r for r in rows if r["board"] == "Coral"]
    names = [r["model"] for r in coral]
    energy = [float(r["energy_mj"]) for r in coral]
    cols = [SEP_C if r["family"] == "separable" else PLAIN_C for r in coral]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(names, energy, color=cols)
    ax.set_ylabel("energy per inference (mJ)")
    ax.set_title("Estimated energy per inference — Coral (datasheet estimate)")
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "energy_coral.png", dpi=140)
    plt.close(fig); print("  energy_coral.png")

    # cross-board energy (the big story: MAX much lower)
    cb = [r for r in rows if r["model"] in ("tiny", "fast", "big") or r["model"].endswith("_MAX")]
    nets = ["tiny", "fast", "big"]
    cor = {r["model"]: float(r["energy_mj"]) for r in rows if r["model"] in nets}
    mx = {r["model"].replace("_MAX", ""): float(r["energy_mj"]) for r in rows if r["model"].endswith("_MAX")}
    x = range(len(nets)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.bar([i - w/2 for i in x], [cor[n] for n in nets], w, label="Coral (~2 W)", color=PLAIN_C)
    ax.bar([i + w/2 for i in x], [mx[n] for n in nets], w, label="MAX78000 (~30 mW)", color=MAX_C)
    ax.set_yscale("log")
    ax.set_xticks(list(x)); ax.set_xticklabels(nets)
    ax.set_ylabel("energy per inference (mJ, log)")
    ax.set_title("Estimated energy per inference, same net (datasheet estimate)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "energy_cross_board.png", dpi=140)
    plt.close(fig); print("  energy_cross_board.png")


def main():
    rows = coral_rows()
    plot_acc_vs_latency_bubble(rows)
    plot_acc_vs_memory(rows)
    plot_kd_pair("separable_small", "KD1_F4small_from_F4big",
                 "Knowledge distillation — separable_small (student F4_small ← F4_big)")
    plot_kd_pair("fast", "KD2_fast_from_F6",
                 "Knowledge distillation — fast (student fast_vgg ← F6/large)")
    plot_curves_four()
    for disp in ("big", "separable_medium", "tiny", "fast", "separable_small"):
        plot_confusion(disp, rows)
    plot_energy()
    print(f"\nplots in {OUT}")


if __name__ == "__main__":
    main()
