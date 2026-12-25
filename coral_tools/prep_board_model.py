#!/usr/bin/env python3
"""
prep_board_model.py — prep the classify_cifar_file board app for one model.

Does the host-side steps so you only build+flash+capture per model:
  1. generate cifar_test.bin + labels for THIS model's input quant (verified)
  2. copy them into examples/classify_cifar_file/
  3. copy the model's *_edgetpu.tflite into coralmicro/models/
  4. patch kModelPath in the .cc + DATA path in CMakeLists

USAGE:
  python prep_board_model.py F4_coral_mobilenet [--per-class 200] [--raw]
  # --raw for models trained without standardization (from coral_out_raw)

Then:
  cd ../../coralmicro && make -C build classify_cifar_file && \
    coral_env/bin/python scripts/flashtool.py -e classify_cifar_file
  # connect serial, capture the REPORT + CONF rows
"""
import argparse
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
CORAL = HERE.parent.parent / "coralmicro"
APP = CORAL / "examples" / "classify_cifar_file"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--raw", action="store_true",
                    help="model trained without standardization (coral_out_raw)")
    args = ap.parse_args()

    # Freshly trained models first, then the ones shipped in this repo.
    tfl_dir = HERE.parent / ("coral_out_raw" if args.raw else "coral_out") / "tflite"
    if not args.raw and not tfl_dir.exists():
        tfl_dir = HERE.parent / "models" / "coral" / "tflite"
    int8 = tfl_dir / f"{args.name}_int8.tflite"
    edgetpu = tfl_dir / f"{args.name}_int8_edgetpu.tflite"
    for p in (int8, edgetpu):
        if not p.exists():
            sys.exit(f"not found: {p}")

    # 1. generate blob + labels (verified against interpreter)
    cmd = [sys.executable, str(HERE / "gen_cifar_header.py"),
           "--model", str(int8), "--per-class", str(args.per_class)]
    if args.raw:
        cmd.append("--no-standardize")
    subprocess.run(cmd, check=True)

    # 2. copy blob + labels into the app
    shutil.copy(HERE / "cifar_test.bin", APP / "cifar_test.bin")
    shutil.copy(HERE / "cifar_test_labels.h", APP / "cifar_test_labels.h")

    # 3. copy edgetpu model into coralmicro/models/
    dst = CORAL / "models" / edgetpu.name
    shutil.copy(edgetpu, dst)

    # 4. patch kModelPath (.cc) + DATA (CMakeLists)
    cc = APP / "classify_cifar_file.cc"
    cc.write_text(re.sub(r'(constexpr char kModelPath\[\] =\s*)"[^"]*"',
                         rf'\1"/models/{edgetpu.name}"', cc.read_text()))
    cml = APP / "CMakeLists.txt"
    cml.write_text(re.sub(r'\$\{PROJECT_SOURCE_DIR\}/models/\S+\.tflite',
                          f'${{PROJECT_SOURCE_DIR}}/models/{edgetpu.name}',
                          cml.read_text()))

    print(f"\nprepped classify_cifar_file for {args.name} "
          f"({'raw' if args.raw else 'standardized'}). Next:")
    print(f"  cd {CORAL} && make -C build classify_cifar_file && \\")
    print(f"    coral_env/bin/python scripts/flashtool.py -e classify_cifar_file")


if __name__ == "__main__":
    main()