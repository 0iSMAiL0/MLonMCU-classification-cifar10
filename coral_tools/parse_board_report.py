#!/usr/bin/env python3
"""
parse_board_report.py — turn a captured classify_cifar_file REPORT into JSON.

Paste/redirect the board's serial REPORT (the block with accuracy/latency/
per-class/CONF rows) into a text file, then:

  python parse_board_report.py <name> report.txt
  # -> results/coral_board/<name>.json

Collects accuracy, latency (best/avg/worst), per-class acc, and the 10x10
confusion matrix from the CONF,... rows.
"""
import json
import pathlib
import re
import sys

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: parse_board_report.py <name> <report.txt>")
    name, src = sys.argv[1], sys.argv[2]
    txt = pathlib.Path(src).read_text()

    acc = re.search(r"accuracy\s*:\s*\d+/\d+\s*=\s*([\d.]+)%", txt)
    lat = re.search(r"latency\s*:\s*avg\s*(\d+)\s*us\s*\|\s*best\s*(\d+)\s*us\s*\|\s*worst\s*(\d+)", txt)
    conf = [[int(v) for v in row.split(",")[1:11]]
            for row in re.findall(r"CONF(?:,\d+){10}", txt)]
    # de-dup: report may be reprinted; take the last full 10-row block
    if len(conf) >= 10:
        conf = conf[-10:]

    per_class = {}
    for c, cls in enumerate(CLASSES):
        if len(conf) == 10:
            tot = sum(conf[c])
            per_class[cls] = round(conf[c][c] / tot, 4) if tot else None

    out = {
        "model": name,
        "source": "Coral Dev Board Micro (Edge TPU), classify_cifar_file, 2000 stratified test imgs",
        "n": 2000,
        "accuracy": round(float(acc.group(1)) / 100, 4) if acc else None,
        "latency_avg_us": int(lat.group(1)) if lat else None,
        "latency_best_us": int(lat.group(2)) if lat else None,
        "latency_worst_us": int(lat.group(3)) if lat else None,
        "latency_note": "best = steady-state; worst = one-time TPU warmup",
        "per_class_acc": per_class,
        "confusion": conf if len(conf) == 10 else None,
    }
    dst = pathlib.Path(__file__).resolve().parent.parent / "results" / "coral_board" / f"{name}.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=2))
    print(f"wrote {dst}: acc={out['accuracy']}  best={out['latency_best_us']}us")


if __name__ == "__main__":
    main()