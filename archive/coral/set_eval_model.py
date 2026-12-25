#!/usr/bin/env python3
"""
set_eval_model.py — point the classify_cifar_eval board app at a given model.

Sweeping all 8 models means, per model: (1) copy its *_edgetpu.tflite into
coralmicro/models/, (2) set kModelPath in the .cc + the DATA path in CMakeLists,
(3) rebuild + flash, (4) run run_coral_eval.py with the matching --model. This
script does (1) and (2) so you only run build/flash/eval.

USAGE:
  python set_eval_model.py F4_coral_mobilenet
  # then:  cd ../../coralmicro && bash build.sh && \
  #        coral_env/bin/python scripts/flashtool.py -e classify_cifar_eval
  #        python run_coral_eval.py --model ../coral_out/tflite/<name>_int8.tflite --n 10000 --out ...

Valid names (the 8 models):
  F4_coral_mobilenet F6_coral_big F4_big F4_small
  common_vgg fast_vgg KD1_F4small_from_F4big KD2_fast_from_F6
"""
import pathlib
import re
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
CORAL = HERE.parent.parent / "coralmicro"          # ~/MA2/MLonMCU/coralmicro
TFLITE_SRC = HERE.parent / "coral_out" / "tflite"  # PROJECT/coral_out/tflite
APP = CORAL / "examples" / "classify_cifar_eval"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    edgetpu = TFLITE_SRC / f"{name}_int8_edgetpu.tflite"
    if not edgetpu.exists():
        sys.exit(f"not found: {edgetpu}")

    # 1. copy edgetpu model into coralmicro/models/
    dst = CORAL / "models" / edgetpu.name
    shutil.copy(edgetpu, dst)
    print(f"copied -> {dst}")

    fname = f"/models/{edgetpu.name}"

    # 2a. patch kModelPath in the .cc
    cc = APP / "classify_cifar_eval.cc"
    txt = cc.read_text()
    txt = re.sub(r'(constexpr char kModelPath\[\] =\s*)"[^"]*"',
                 rf'\1"{fname}"', txt)
    cc.write_text(txt)

    # 2b. patch the DATA path in CMakeLists
    cml = APP / "CMakeLists.txt"
    t2 = cml.read_text()
    t2 = re.sub(r'\$\{PROJECT_SOURCE_DIR\}/models/\S+\.tflite',
                f'${{PROJECT_SOURCE_DIR}}/models/{edgetpu.name}', t2)
    cml.write_text(t2)

    print(f"set kModelPath + DATA -> {fname}")
    print(f"\nNext:\n  cd {CORAL} && bash build.sh && \\\n"
          f"    coral_env/bin/python scripts/flashtool.py -e classify_cifar_eval\n"
          f"  python run_coral_eval.py --model {TFLITE_SRC}/{name}_int8.tflite "
          f"--n 10000 --out coral_board_{name}.json")


if __name__ == "__main__":
    main()