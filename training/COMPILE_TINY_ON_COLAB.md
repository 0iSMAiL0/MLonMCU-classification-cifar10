# Compile tiny_vgg for the Edge TPU (one file, on Colab)

The 8 earlier models were edgetpu-compiled on Colab; tiny needs the same.
edgetpu_compiler can't install locally here (needs sudo). Do this on Colab:

1. Upload `coral_out/tflite/tiny_vgg_int8.tflite` (from the laptop) to Colab, OR
   if coral_out/ is on your Drive, cd there.

2. Install + compile (Colab cell):
```python
!echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" \
    | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
!curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
!sudo apt-get update -q && sudo apt-get install -y edgetpu-compiler
!edgetpu_compiler -s tiny_vgg_int8.tflite
```
The log should say "8/8 ops mapped to Edge TPU" (CONV_2D x3, MAX_POOL_2D x3,
MEAN, FULLY_CONNECTED) — same as fast_vgg.

3. Download `tiny_vgg_int8_edgetpu.tflite` into the laptop's
   `coral_out/tflite/`. Then on the laptop:
```bash
cd coral_package
../.venv/bin/python prep_board_model.py tiny_vgg --per-class 200
cd ../../coralmicro && make -C build classify_cifar_file && \
    coral_env/bin/python scripts/flashtool.py -e classify_cifar_file
# capture serial REPORT, then:
../PROJECT/coral_package/... parse_board_report.py tiny_vgg <report.txt>
```

tiny host INT8 acc = 75.73% (float 75.75%); MAX tiny board = 76.52% -> same net,
same accuracy both boards. After board latency, regenerate plots (coral_plots.py)
— tiny completes the main plots + the cleanest cross-board pair.
