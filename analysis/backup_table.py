"""
backup_table.py — one comprehensive backup-slide table of ALL results
(7 Coral + 3 MAX78000), rendered to PNG + written as a clean CSV.

Columns: model, board, MMAC, size(KB), accuracy(%), latency(us), throughput
(inf/s, GMAC/s), MACs/cycle, energy(uJ/inf), efficiency(MACs/uJ).

Energy = datasheet-power estimate (Coral ~2W, MAX78000 CNN ~30mW) x measured
latency — see docs/ENERGY_ESTIMATES.md. Latency/MACs/throughput measured.
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "plots"; OUT.mkdir(exist_ok=True)

ORDER = ["tiny", "fast", "big", "large",
         "separable_small", "separable_medium", "separable_large",
         "tiny_MAX", "fast_MAX", "big_MAX"]


def load():
    rows = {r["model"]: r for r in csv.DictReader(open(RESULTS / "model_summary.csv"))}
    return [rows[m] for m in ORDER if m in rows]


# display-clean columns: (header, key, formatter)
COLS = [
    ("Model",         lambda r: r["model"].replace("_MAX", "")),
    ("Board",         lambda r: r["board"]),
    ("MMAC",          lambda r: f"{float(r['mmac']):.1f}"),
    ("Size\n(KB)",    lambda r: f"{float(r['size_kb']):.0f}"),
    ("Acc\n(%)",      lambda r: f"{float(r['board_acc'])*100:.1f}"),
    ("Latency\n(µs)", lambda r: f"{int(r['lat_best_us']):,}"),
    ("inf/s",         lambda r: f"{int(r['inf_per_s']):,}"),
    ("GMAC/s",        lambda r: f"{float(r['gmac_s']):.1f}"),
    ("MACs/\ncycle",  lambda r: f"{float(r['macs_per_cycle']):.1f}"),
    ("Energy\n(µJ/inf)", lambda r: f"{float(r['energy_mj'])*1000:,.0f}"),
    ("Eff.\n(MACs/µJ)",  lambda r: f"{float(r['macs_per_uj']):,.0f}"),
]

PLAIN = "#dbe9f6"; SEP = "#f6dbe1"; MAXC = "#fdf0d5"


def main():
    rows = load()
    headers = [c[0] for c in COLS]
    table = [[fmt(r) for _, fmt in COLS] for r in rows]

    fig, ax = plt.subplots(figsize=(15, 4.6))
    ax.axis("off")
    tb = ax.table(cellText=table, colLabels=headers, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9)
    tb.scale(1, 1.9)

    # color rows by board/family; bold header
    for j in range(len(headers)):
        c = tb[0, j]; c.set_facecolor("#2b2d42"); c.set_text_props(color="white", fontweight="bold")
    for i, r in enumerate(rows, start=1):
        if r["board"] == "MAX78000":
            bg = MAXC
        else:
            bg = SEP if r["family"] == "separable" else PLAIN
        for j in range(len(headers)):
            tb[i, j].set_facecolor(bg)

    ax.set_title("All models — measured results (7 Coral Edge TPU + 3 MAX78000)\n"
                 "energy = datasheet-power estimate (Coral ≈2 W, MAX78000 CNN ≈30 mW); "
                 "latency, MACs, throughput measured on-board",
                 fontsize=11, pad=14)
    # legend strip
    ax.text(0.01, -0.04, "■ plain (VGG)", color="#1b6ca8", transform=ax.transAxes, fontsize=9)
    ax.text(0.14, -0.04, "■ depthwise-separable", color="#d1495b", transform=ax.transAxes, fontsize=9)
    ax.text(0.34, -0.04, "■ MAX78000", color="#c8860b", transform=ax.transAxes, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / "backup_all_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  plots/backup_all_results.png")

    # clean ordered CSV (µJ/inf added)
    out = RESULTS / "all_results.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "board", "family", "params", "MMAC", "size_KB",
                    "host_float_acc", "host_int8_acc", "board_acc",
                    "latency_us", "inf_per_s", "GMAC_s", "MACs_per_cycle",
                    "energy_uJ_per_inf", "efficiency_MACs_per_uJ"])
        for r in rows:
            w.writerow([r["model"].replace("_MAX", ""), r["board"], r["family"],
                        r["params"], r["mmac"], r["size_kb"],
                        r["host_float"], r["host_int8"], r["board_acc"],
                        r["lat_best_us"], r["inf_per_s"], r["gmac_s"],
                        r["macs_per_cycle"],
                        round(float(r["energy_mj"]) * 1000, 1),  # uJ/inf
                        r["macs_per_uj"]])
    print(f"  {out.name}")


if __name__ == "__main__":
    main()
