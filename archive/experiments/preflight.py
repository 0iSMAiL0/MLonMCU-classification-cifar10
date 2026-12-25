"""
preflight.py - TRAINING-FREE checks. Safe to run with no GPU / before training.

  1. Build every campaign architecture and run the MAX78000/Coral constraint +
     cost analyzer (params, weight KB @8/4-bit, MACs, peak activation, FC width,
     fit verdict). Saves results/ARCH_ANALYSIS.md.
  2. Plumbing smoke test: INT8-quantize ONE *untrained* model and run inference
     on a few images, to confirm the PTQ + eval pipeline works end-to-end.
     (Accuracy here is meaningless - weights are random. No fit() is called.)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import common
import run_experiment as R
import campaign as C

common.setup(verbose=True)
data = common.load_cifar10()


def build(cfg):
    norm = common.make_norm_layer(data["x_train"])
    return R._build(cfg, norm)


# ---------------- 1. analyze all architectures ----------------
rows = []
print("\n" + "=" * 110)
print("ARCHITECTURE ANALYSIS (no training)")
print("=" * 110)
for cfg in C.EXPERIMENTS:
    m = build(cfg)
    rep = common.analyze_model(m, name=cfg["name"], weight_bits=cfg.get("weight_bits", 8))
    rows.append((cfg, rep, m.count_params()))
    fit = "PASS" if rep.max78000_fit else "FAIL"
    print(f"{cfg['name']:24s} [{cfg['phase']}] params={rep.n_params:>8,} | "
          f"w={rep.weight_kb_8bit:6.1f}KB@8b/{rep.weight_kb_4bit:5.1f}@4b | "
          f"{rep.total_mmac:6.1f} MMAC | act={rep.peak_act_kb:6.1f}KB | "
          f"FCin={rep.fc_max_in:>4d} | MAX78000:{fit}")
    if rep.issues:
        for i in rep.issues:
            print(f"        - {i}")

# markdown table
cols = ["name", "phase", "params", "weight_KB_8b", "weight_KB_4b", "MMAC",
        "peak_act_KB", "FC_in", "MAX78000_fit", "notes"]
lines = ["# Architecture analysis (training-free)\n",
         "MAX78000 budget: weights <= 432 KB @8-bit (864 KB @4-bit), activations <= 512 KB, "
         "FC inputs <= 1024, conv 3x3/1x1 only, ReLU only.\n",
         "| " + " | ".join(cols) + " |",
         "| " + " | ".join("---" for _ in cols) + " |"]
for cfg, rep, _ in rows:
    lines.append("| " + " | ".join([
        cfg["name"], cfg["phase"], f"{rep.n_params:,}",
        f"{rep.weight_kb_8bit:.1f}", f"{rep.weight_kb_4bit:.1f}",
        f"{rep.total_mmac:.1f}", f"{rep.peak_act_kb:.1f}", str(rep.fc_max_in),
        "PASS" if rep.max78000_fit else "FAIL",
        cfg.get("notes", "")[:70]]) + " |")
(common.RESULTS / "ARCH_ANALYSIS.md").write_text("\n".join(lines) + "\n")
print(f"\n[saved] {common.RESULTS / 'ARCH_ANALYSIS.md'}")

n_fit = sum(1 for _, r, _ in rows if r.max78000_fit)
print(f"\n{n_fit}/{len(rows)} architectures fit the MAX78000 weight+memory budget.")

# ---------------- 2. INT8 PTQ plumbing smoke test (untrained) ----------------
print("\n" + "=" * 110)
print("INT8 PTQ PLUMBING SMOKE TEST (untrained model -> accuracy is random; just checks the pipeline)")
print("=" * 110)
cfg = C.by_name(["A1_vgg_ref"])[0]
m = build(cfg)
tfl = common.to_int8_tflite(m, data["x_train"], n_repr=100)
acc = common.eval_tflite(tfl, data["x_test"], data["y_test"], max_n=200)
print(f"  converted OK: tflite={len(tfl)/1024:.1f} KB | untrained int8 acc on 200 imgs = {acc:.3f} (~0.1 expected)")
print("\nPREFLIGHT DONE. No training was performed.")
