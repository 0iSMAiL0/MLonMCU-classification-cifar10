"""
curve_plots.py — clean training-curve plots, one concern per figure, distinct
colors per net (train = dashed, val = solid).

Figures -> ./plots/ :
  curves_coral_plain      tiny, fast, big, large            (Coral, tflite)
  curves_max_plain        tiny, fast, big                   (MAX, ai8x)  [no MAX large]
  curves_coral_separable  separable_small/medium/large       (Coral)
  curves_kd_fast          fast no-KD vs KD                   (Coral)

Coral history CSVs: accuracy,val_accuracy in [0,1].
MAX curve CSVs (presentation/data/curve_*.csv): train_top1,val_top1 in %.
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
HIST = HERE / "RESULT_COPIED_FROM_COLAB" / "history"
MAXDATA = HERE.parent / "presentation" / "data"
OUT = HERE / "plots"
OUT.mkdir(exist_ok=True)

# distinct, color-blind-friendly palette (one per net within a figure)
PALETTE = ["#1b6ca8", "#d1495b", "#66a61e", "#e6ab02", "#7570b3", "#e7298a"]

REV = {  # display -> coral history key
    "tiny": "tiny_vgg", "fast": "fast_vgg", "big": "common_vgg", "large": "F6_coral_big",
    "separable_small": "F4_small", "separable_medium": "F4_coral_mobilenet",
    "separable_large": "F4_big"}


def coral_hist(disp):
    f = HIST / f"{REV[disp]}_history.csv"
    if not f.exists():
        return None
    r = list(csv.DictReader(open(f)))
    return ([int(x["epoch"]) for x in r],
            [float(x["accuracy"]) * 100 for x in r],
            [float(x["val_accuracy"]) * 100 for x in r])


def max_hist(name):  # name in {tiny, fast, common}
    f = MAXDATA / f"curve_{name}.csv"
    if not f.exists():
        # try the explicit variants
        for alt in (f"curve_{name}_8bit.csv", f"curve_{name}_nokd_8bit.csv"):
            if (MAXDATA / alt).exists():
                f = MAXDATA / alt; break
    if not f.exists():
        return None
    r = list(csv.DictReader(open(f)))
    return ([int(x["epoch"]) for x in r],
            [float(x["train_top1"]) for x in r],
            [float(x["val_top1"]) for x in r])


def plot_set(curves, title, fname, ylim=None, qat_epoch=None):
    """curves: list of (label, (ep,ta,va)). qat_epoch: draw a QAT-start marker."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for i, (label, data) in enumerate(curves):
        if data is None:
            print(f"  [skip-curve] {label}"); continue
        ep, ta, va = data
        c = PALETTE[i % len(PALETTE)]
        ax.plot(ep, va, color=c, lw=1.8, label=f"{label} (val)")
        ax.plot(ep, ta, color=c, lw=1.0, ls="--", alpha=0.7)  # train dashed, same color
    if qat_epoch is not None:
        ax.axvline(qat_epoch, color="gray", ls=":", lw=1.2)
        ax.text(qat_epoch + 2, ax.get_ylim()[0] + 3,
                f"QAT starts (ep {qat_epoch})", fontsize=8, color="gray")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy (%)   — solid = val, dashed = train")
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=140); plt.close(fig)
    print(f"  {fname}")


def main():
    # Coral plain: tiny, fast, big, large
    plot_set([("tiny", coral_hist("tiny")), ("fast", coral_hist("fast")),
              ("big", coral_hist("big")), ("large", coral_hist("large"))],
             "Coral (TFLite) training — plain VGG family", "curves_coral_plain.png")

    # MAX plain: tiny, fast, big(=common). No MAX 'large'.
    plot_set([("tiny", max_hist("tiny")), ("fast", max_hist("fast")),
              ("big", max_hist("common"))],
             "MAX78000 (ai8x QAT) training — plain VGG family", "curves_max_plain.png",
             qat_epoch=210)

    # Coral separable
    plot_set([("separable_small", coral_hist("separable_small")),
              ("separable_medium", coral_hist("separable_medium")),
              ("separable_large", coral_hist("separable_large"))],
             "Coral (TFLite) training — depthwise-separable family",
             "curves_coral_separable.png")

    # KD: fast no-KD vs KD
    base = coral_hist("fast")
    kdf = HIST / "KD2_fast_from_F6_history.csv"
    kd = None
    if kdf.exists():
        r = list(csv.DictReader(open(kdf)))
        kd = ([int(x["epoch"]) for x in r],
              [float(x["accuracy"]) * 100 for x in r],
              [float(x["val_accuracy"]) * 100 for x in r])
    plot_set([("fast no-KD", base), ("fast KD (<- large)", kd)],
             "Knowledge distillation — fast (student <- large/F6)",
             "curves_kd_fast.png")


if __name__ == "__main__":
    main()
