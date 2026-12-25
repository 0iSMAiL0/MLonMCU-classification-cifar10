#!/usr/bin/env python3
"""
Generate all presentation figures into presentation/plots/.

Run from the PROJECT root (so the venv + relative paths resolve):
    .venv/bin/python presentation/make_plots.py

Produces:
  - train_curves_<model>.png  : per-epoch train/val Top-1 accuracy + loss
  - accuracy_vs_size.png       : host ablations, INT8 test-acc vs params (MAX-legal flagged)
  - cpu_vs_accel_speedup.png   : measured M4-CPU vs accelerator latency + speedup
  - perlayer_cpu_<model>.png   : measured per-layer CPU latency (us)
  - board_perclass_<model>.png : measured-on-board per-class accuracy
  - confusion_<model>.png      : measured-on-board confusion matrix (if JSON has it)

Data sources (all under presentation/data/ or results/):
  - training_logs/*.log    : ai8x-training logs (parsed for per-epoch curves)
  - host_ablations.csv     : TF/Keras host experiment table
  - ../results/board/*.json: on-board eval output (run_board_eval.py --out ...)
The measured latency numbers are hard-coded constants below (from the board runs;
see final_models/MAX78000_*.md).
"""
import csv
import json
import re
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
LOGS = HERE / "data" / "training_logs"

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# ---- measured-on-board results (from final_models/MAX78000_*.md) -------------
ACCEL_US = {"tiny": 673, "fast": 1248, "common": 2630}          # @50 MHz CNN clk
CPU_US   = {"tiny": 83839, "fast": 268345, "common": 930022}    # @100 MHz M4
CPU_PERLAYER = {  # measured best-run per-layer us
    "tiny":   [25731, 29899, 27865, 344],
    "fast":   [43633, 111016, 113054, 642],
    "common": [43633, 214209, 111082, 226343, 113054, 221018, 683],
}


# ============================================================ training curves
def parse_ai8x_log(path):
    """Return dict of per-epoch arrays + qat_epoch + best (the official ==> Best,
    which is the QUANTIZED accuracy that actually deploys)."""
    train_top1, train_loss, val_top1, val_loss = {}, {}, {}, {}
    re_train = re.compile(r"Epoch: \[(\d+)\]\[\s*(\d+)/\s*\2\]\s+Overall Loss "
                          r"([\d.]+).*?Top1\s+([\d.]+)")
    re_val = re.compile(r"==> Top1:\s+([\d.]+)\s+Top5:\s+[\d.]+\s+Loss:\s+([\d.]+)")
    re_best = re.compile(r"==> Best \[Top1:\s+([\d.]+).*?on epoch:\s+(\d+)")
    qat_epoch = None
    best_top1, best_epoch = None, None
    cur_epoch = None
    for line in open(path, errors="ignore"):
        m = re_train.search(line)
        if m:
            e = int(m.group(1))
            train_loss[e] = float(m.group(3))
            train_top1[e] = float(m.group(4))
            cur_epoch = e
            continue
        m = re_val.search(line)
        if m and cur_epoch is not None:
            val_top1[cur_epoch] = float(m.group(1))
            val_loss[cur_epoch] = float(m.group(2))
            continue
        m = re_best.search(line)
        if m:
            best_top1 = float(m.group(1)); best_epoch = int(m.group(2))
            continue
        if qat_epoch is None and "quantization aware training (QAT)" in line \
                and cur_epoch is not None:
            qat_epoch = cur_epoch
    ep = sorted(set(train_top1) & set(val_top1))
    return {
        "epoch": np.array(ep),
        "train_top1": np.array([train_top1[e] for e in ep]),
        "train_loss": np.array([train_loss[e] for e in ep]),
        "val_top1": np.array([val_top1[e] for e in ep]),
        "val_loss": np.array([val_loss[e] for e in ep]),
        "qat_epoch": qat_epoch,
        "best_top1": best_top1,
        "best_epoch": best_epoch,
    }


def plot_training_curves():
    for log in sorted(LOGS.glob("*.log")):
        name = log.stem
        short = name.split("___")[0].replace("maxvgg_", "")
        d = parse_ai8x_log(log)
        if len(d["epoch"]) < 2:
            print(f"  [skip] {name}: too few epochs parsed")
            continue
        # also dump the parsed curve to CSV for reuse
        csv_path = HERE / "data" / f"curve_{short}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_top1", "val_top1", "train_loss", "val_loss"])
            for i, e in enumerate(d["epoch"]):
                w.writerow([e, d["train_top1"][i], d["val_top1"][i],
                            d["train_loss"][i], d["val_loss"][i]])

        # Official deployed accuracy = the quantized ==> Best (NOT the float peak).
        best = d["best_top1"] if d["best_top1"] is not None else d["val_top1"].max()
        be = d["best_epoch"] if d["best_epoch"] is not None \
            else int(d["epoch"][d["val_top1"].argmax()])
        qat = d["qat_epoch"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax in (ax1, ax2):
            if qat is not None:
                ax.axvline(qat, ls=":", c="purple", lw=1.2)
        ax1.plot(d["epoch"], d["train_top1"], label="train", lw=1.3)
        ax1.plot(d["epoch"], d["val_top1"], label="val", lw=1.3)
        ax1.axhline(best, ls="--", c="gray", lw=0.8)
        ax1.annotate(f"deployed best {best:.2f}% (ep {be}, quantized)", (be, best),
                     textcoords="offset points", xytext=(-8, -16), fontsize=8)
        if qat is not None:
            ax1.annotate("QAT starts", (qat, ax1.get_ylim()[0]),
                         color="purple", fontsize=8, rotation=90,
                         textcoords="offset points", xytext=(2, 4), va="bottom")
        ax1.set(xlabel="epoch", ylabel="Top-1 accuracy (%)", title=f"{short}: accuracy")
        ax1.legend(loc="lower right"); ax1.grid(alpha=0.3)

        ax2.plot(d["epoch"], d["train_loss"], label="train", lw=1.3)
        ax2.plot(d["epoch"], d["val_loss"], label="val", lw=1.3)
        ax2.set(xlabel="epoch", ylabel="loss", title=f"{short}: loss")
        ax2.legend(); ax2.grid(alpha=0.3)

        qtxt = f"  (QAT @ ep {qat})" if qat is not None else ""
        fig.suptitle(f"MAX78000 QAT training — maxvgg_{short}{qtxt}",
                     fontweight="bold")
        fig.tight_layout()
        out = PLOTS / f"train_curves_{short}.png"
        fig.savefig(out, dpi=140); plt.close(fig)
        print(f"  wrote {out.name}  (deployed best {best:.2f}% @ ep {be}"
              f"{', QAT @ '+str(qat) if qat else ''})")


# ======================================================= accuracy vs size (host)
def plot_accuracy_vs_size():
    csv_path = HERE / "data" / "host_ablations.csv"
    if not csv_path.exists():
        print("  [skip] host_ablations.csv missing"); return
    rows = list(csv.DictReader(open(csv_path)))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for r in rows:
        try:
            p = int(r["n_params"]); a = float(r["test_acc_int8"]) * 100
        except (ValueError, KeyError):
            continue
        fit = r.get("max78000_fit", "").strip().lower() == "true"
        ax.scatter(p / 1000, a, s=45,
                   c=("tab:green" if fit else "tab:red"),
                   marker=("o" if fit else "x"))
        ax.annotate(r["name"], (p / 1000, a), fontsize=6.5,
                    textcoords="offset points", xytext=(4, 3))
    ax.scatter([], [], c="tab:green", marker="o", label="fits MAX78000")
    ax.scatter([], [], c="tab:red", marker="x", label="too big / illegal")
    ax.set(xlabel="parameters (thousands)", ylabel="INT8 test accuracy (%)",
           title="Host ablations: accuracy vs model size (CIFAR-10, INT8)")
    ax.set_xscale("log"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = PLOTS / "accuracy_vs_size.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"  wrote {out.name}")


# ================================================== CPU vs accelerator speedup
def plot_cpu_vs_accel():
    models = ["tiny", "fast", "common"]
    x = np.arange(len(models))
    accel = [ACCEL_US[m] / 1000 for m in models]   # ms
    cpu = [CPU_US[m] / 1000 for m in models]        # ms
    speedup = [CPU_US[m] / ACCEL_US[m] for m in models]

    fig, ax = plt.subplots(figsize=(8, 5))
    w = 0.38
    ax.bar(x - w/2, accel, w, label="CNN accelerator @50 MHz", color="tab:green")
    ax.bar(x + w/2, cpu, w, label="M4 CPU (CMSIS-NN) @100 MHz", color="tab:red")
    ax.set_yscale("log")
    ax.set(xticks=x, xlabel="model", ylabel="latency per inference (ms, log)",
           title="MAX78000: CPU vs CNN-accelerator inference latency")
    ax.set_xticklabels(models)
    for i, s in enumerate(speedup):
        ax.annotate(f"{s:.0f}× faster", (i, cpu[i]), ha="center",
                    textcoords="offset points", xytext=(0, 6), fontsize=9,
                    fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = PLOTS / "cpu_vs_accel_speedup.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"  wrote {out.name}  (speedups: " +
          ", ".join(f"{m} {s:.0f}x" for m, s in zip(models, speedup)) + ")")


def plot_perlayer_cpu():
    for m, lat in CPU_PERLAYER.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        lat_ms = np.array(lat) / 1000
        ax.bar(range(len(lat)), lat_ms, color="tab:red")
        ax.set(xlabel="layer", ylabel="CPU latency (ms)",
               title=f"maxvgg_{m}: per-layer CPU time (M4, CMSIS-NN)")
        ax.set_xticks(range(len(lat)))
        for i, v in enumerate(lat_ms):
            ax.annotate(f"{v:.1f}", (i, v), ha="center",
                        textcoords="offset points", xytext=(0, 3), fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        out = PLOTS / f"perlayer_cpu_{m}.png"
        fig.savefig(out, dpi=140); plt.close(fig)
        print(f"  wrote {out.name}")


# ===================================================== board eval (per-class / confusion)
def plot_board_eval():
    board_dir = PROJ / "results" / "board"
    for jf in sorted(board_dir.glob("*.json")):
        d = json.loads(jf.read_text())
        model = d.get("model", jf.stem)
        # per-class accuracy bar
        pca = d.get("per_class_acc")
        if pca:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            classes = list(pca.keys())
            vals = [pca[c] * 100 for c in classes]
            ax.bar(classes, vals, color="tab:blue")
            ax.axhline(d.get("accuracy", 0) * 100, ls="--", c="k", lw=1,
                       label=f"overall {d.get('accuracy', 0)*100:.0f}%")
            ax.set(ylabel="accuracy (%)", ylim=(0, 105),
                   title=f"On-board per-class accuracy — {model} "
                         f"(n={d.get('n','?')})")
            ax.legend()
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
            ax.grid(alpha=0.3, axis="y")
            fig.tight_layout()
            out = PLOTS / f"board_perclass_{model}.png"
            fig.savefig(out, dpi=140); plt.close(fig)
            print(f"  wrote {out.name}")
        # confusion matrix (only if the eval saved it)
        conf = d.get("confusion")
        if conf:
            conf = np.array(conf)
            labels = d.get("classes", CLASSES)
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            im = ax.imshow(conf, cmap="Blues")
            ax.set(xticks=range(len(labels)), yticks=range(len(labels)),
                   xlabel="predicted", ylabel="true",
                   title=f"Confusion (on-board) — {model}")
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(labels, fontsize=8)
            mx = conf.max() if conf.size else 1
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if conf[i, j]:
                        ax.text(j, i, conf[i, j], ha="center", va="center",
                                fontsize=7,
                                color="white" if conf[i, j] > mx/2 else "black")
            fig.colorbar(im, fraction=0.046)
            fig.tight_layout()
            out = PLOTS / f"confusion_{model}.png"
            fig.savefig(out, dpi=140); plt.close(fig)
            print(f"  wrote {out.name}")
        else:
            print(f"  [note] {jf.name} has no 'confusion' field — re-run "
                  f"run_board_eval.py (now saves it) for a confusion-matrix plot")


if __name__ == "__main__":
    print("Training curves:");          plot_training_curves()
    print("Accuracy vs size:");          plot_accuracy_vs_size()
    print("CPU vs accelerator:");        plot_cpu_vs_accel()
    print("Per-layer CPU:");             plot_perlayer_cpu()
    print("Board eval:");                plot_board_eval()
    print(f"\nDone. Figures in {PLOTS}")