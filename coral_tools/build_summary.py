"""
build_summary.py — (re)build results/model_summary.csv: the per-model metrics table.

This is the single source for MMAC / latency / throughput / MACs-cycle / energy.

CLOCKS (used only for MACs/cycle):
  Coral Edge TPU = 250 MHz. VERIFIED: coralmicro OpenDevice() defaults to
    PerformanceMode::kHigh (edgetpu_manager.h:118), and kHigh sets the GCB/TPU
    core clock to 250 MHz (edgetpu_driver.cc). kMax would be 500 MHz but we use
    the default. Our apps call OpenDevice() with no arg -> 250 MHz.
  MAX78000 CNN = 50 MHz (PCLK; documented + what we set).

MAC COUNTS:
  Coral = coral_models.py macs() (THEORETICAL, from Keras layer shapes:
    Conv2D kH*kW*Cin*Cout*Hout*Wout; SeparableConv2D = depthwise + pointwise;
    Dense Cin*units; pooling/BN/act not counted).
  MAX   = ai8x SYNTHESIZER log ('Hardware: N macc') — same architectural count.

ENERGY = datasheet-power estimate (NOT measured; no power rail on either board):
  Coral ~2 W, MAX78000 CNN ~30 mW. See docs/ENERGY_ESTIMATES.md.
"""
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
from model_registry import CORAL_RENAME, FAMILY, MAIN_CORAL

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
META = json.loads((ROOT / "models" / "coral" / "results.json").read_text())
REV = {v: k for k, v in CORAL_RENAME.items()}

P_TPU_W, P_CNN_W = 2.0, 0.030
CLK_TPU, CLK_CNN = 250e6, 50e6          # Coral kHigh = 250 MHz (verified)

MAX = {"tiny": (2_802_304, 673, 24),
       "fast": (10_323_200, 1248, 92),
       "big":  (38_634_752, 2630, 282)}
MAX_ACC = {"tiny": 0.7652, "fast": 0.8216, "big": 0.8874}


def row(model, family, params, macs, kb, hf, hi, board, lat_us, P, clk, bn):
    s = lat_us / 1e6
    return dict(model=model, board=bn, family=family, params=params,
                mmac=round(macs / 1e6, 2), size_kb=kb, host_float=hf, host_int8=hi,
                board_acc=board, lat_best_us=lat_us, inf_per_s=round(1 / s),
                gmac_s=round(macs / s / 1e9, 2),
                macs_per_cycle=round(macs / (s * clk), 1),
                energy_mj=round(P * s * 1000, 3),
                macs_per_uj=round(macs / (P * s) / 1e6, 1))


def main():
    rows = []
    for disp in MAIN_CORAL:
        ok = REV[disp]; m = META[ok]
        b = json.loads((RESULTS / "coral_board" / f"{ok}.json").read_text())
        rows.append(row(disp, FAMILY[disp], m["params"], int(m["mmac"] * 1e6),
                        m["tflite_kb"], m["float_acc"], m["int8_acc"],
                        b["accuracy"], b["latency_best_us"], P_TPU_W, CLK_TPU, "Coral"))
    for net, (macs, lat, kb) in MAX.items():
        rows.append(row(net + "_MAX", "plain", None, macs, kb, None, None,
                        MAX_ACC[net], lat, P_CNN_W, CLK_CNN, "MAX78000"))

    cols = ["model", "board", "family", "params", "mmac", "size_kb",
            "host_float", "host_int8", "board_acc", "lat_best_us", "inf_per_s",
            "gmac_s", "macs_per_cycle", "energy_mj", "macs_per_uj"]
    with open(RESULTS / "model_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow(r)
    print("wrote results/model_summary.csv (Coral 250 MHz / MAX 50 MHz)")


if __name__ == "__main__":
    main()
