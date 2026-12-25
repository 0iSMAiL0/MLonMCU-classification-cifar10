"""
parse_colab_log.py — recover per-epoch training curves from a pasted Colab log.

The Colab run used `!python` so the Keras History objects were lost; only
results.json (final metrics) survived. But the verbose=2 stdout printed one
line per epoch. This parser reconstructs the per-epoch CSVs that the (now-added)
CSVLogger callback would have produced, so make_plots.py can read them.

It splits the log on the `=== TRAIN <name> ===` / `=== DISTILL <name>: ... ===`
section headers and, within each section, parses the Keras verbose=2 epoch lines:

    391/391 - 9s - 24ms/step - accuracy: 0.8112 - loss: 0.5447 - val_accuracy: 0.7880 - val_loss: 0.6459

Writes coral_out-style CSVs to RESULT_COPIED_FROM_COLAB/history/<name>_history.csv
with columns: epoch,accuracy,loss,val_accuracy,val_loss  (Keras CSVLogger order).

USAGE:
    python parse_colab_log.py
"""
import csv
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
LOG = HERE / "RESULT_COPIED_FROM_COLAB" / "result.txt"
OUT = HERE / "RESULT_COPIED_FROM_COLAB" / "history"

# === TRAIN F4_big ===   or   === DISTILL KD1_F4small_from_F4big: F4_small <- F4_big ===
HEADER = re.compile(r"^===\s+(?:TRAIN|DISTILL)\s+([A-Za-z0-9_]+)")

# Pull each "key: value" float pair out of an epoch line; robust to field order.
PAIR = re.compile(r"(accuracy|loss|val_accuracy|val_loss):\s*([0-9.]+)")
# Only treat a line as an epoch line if it looks like the Keras step line.
EPOCH_LINE = re.compile(r"^\s*\d+/\d+\s+-\s+\d+s\b")


def parse():
    text = LOG.read_text().splitlines()
    sections: dict[str, list[dict]] = {}
    current = None
    for line in text:
        m = HEADER.match(line)
        if m:
            current = m.group(1)
            sections[current] = []
            continue
        if current is None:
            continue
        if not EPOCH_LINE.match(line):
            continue
        vals = {k: float(v) for k, v in PAIR.findall(line)}
        # require the 4 metrics; skip malformed/partial lines
        if {"accuracy", "loss", "val_accuracy", "val_loss"} <= vals.keys():
            sections[current].append(vals)
    return sections


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sections = parse()
    if not sections:
        raise SystemExit(f"No model sections found in {LOG}")
    cols = ["epoch", "accuracy", "loss", "val_accuracy", "val_loss"]
    for name, rows in sections.items():
        path = OUT / f"{name}_history.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for i, r in enumerate(rows):
                w.writerow([i, r["accuracy"], r["loss"],
                            r["val_accuracy"], r["val_loss"]])
        best = max(r["val_accuracy"] for r in rows) if rows else 0.0
        print(f"{name:32s} {len(rows):3d} epochs  best val_acc={best:.4f}  -> {path.name}")


if __name__ == "__main__":
    main()