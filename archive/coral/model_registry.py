"""
model_registry.py — single source of truth for presentation model names,
families, MMAC, and total-OPs, plus the MAX78000 cross-board baseline.

NAMING (display names used in all main plots/tables):
  Plain/VGG family (channels x conv-per-stage):
    tiny    [16,32,64] x1   (= MAX 'tiny')
    fast    [32,64,128] x1  (= MAX 'fast')
    big     [32,64,128] x2  (= MAX 'common')          (was common_vgg)
    large   [64,128,256] x2 plain                      (was F6_coral_big)
  Separable family (depthwise-separable, own size ladder):
    separable_small   [32,64,128] x1 sep               (was F4_small)
    separable_medium  [64,128,256] x2 sep, MobileNet   (was F4_coral_mobilenet)
    separable_large   [96,192,384] x3 sep              (was F4_big)

SOURCES (stated for the slides):
  - Coral MMAC: coral_models.py macs() — counts multiply-accumulates of every
    Conv2D and Dense, and for SeparableConv2D BOTH the depthwise and pointwise
    stages (depthwise = K*K*Cin*Hout*Wout, pointwise = Cin*Cout*Hout*Wout).
    Pooling/BN/activation are not counted (they are not MACs). Total OPs ~= 2x
    MMAC (one multiply + one add per MAC); we report MMAC, the standard metric.
  - MAX78000 MACs: the ai8x SYNTHESIZER report (synthed_max/<model>/log.txt ->
    "SUMMARY OF OPS" -> the 'macc' value), i.e. the exact ops the hardware runs.
  - Coral latency/accuracy: measured on the Coral Dev Board Micro (Edge TPU),
    classify_cifar_file, 2000 stratified CIFAR-10 test images, best/steady-state.
  - MAX78000 latency: measured on MAX78000FTHR (synth KAT "inference time"),
    CNN @ PCLK 50 MHz; accuracy from the UART board_eval harness.
"""

# old coral_out / board_results key  ->  display name
CORAL_RENAME = {
    "tiny_vgg":           "tiny",
    "fast_vgg":           "fast",
    "common_vgg":         "big",
    "F6_coral_big":       "large",
    "F4_small":           "separable_small",
    "F4_coral_mobilenet": "separable_medium",
    "F4_big":             "separable_large",
}

# display name -> family ("plain" | "separable")
FAMILY = {
    "tiny": "plain", "fast": "plain", "big": "plain", "large": "plain",
    "separable_small": "separable", "separable_medium": "separable",
    "separable_large": "separable",
}

# models that go in the MAIN presentation plots (deployed + measured)
MAIN_CORAL = ["tiny", "fast", "big", "large",
              "separable_small", "separable_medium", "separable_large"]

# KD and any other non-main models -> kept but plotted only in the 'extra' folder
EXTRA_CORAL_KEYS = ["KD1_F4small_from_F4big", "KD2_fast_from_F6"]

# MAX78000 measured baseline (source: final_models/MAX78000_MEASURED.md).
# name -> (MMAC, latency_us, bits, note). 'common' is shown at both 4 and 8 bit
# (identical latency; 4-bit only halves weight memory).
MAX_MEASURED = {
    "tiny":        {"mmac": 2.802304, "lat_us": 673,  "bits": 8},
    "fast":        {"mmac": 10.323200, "lat_us": 1248, "bits": 8},
    "big_4bit":    {"mmac": 38.634752, "lat_us": 2630, "bits": 4},  # MAX 'common' 4b
    "big_8bit":    {"mmac": 38.634752, "lat_us": 2630, "bits": 8},  # MAX 'common' 8b
}
# which display name each MAX entry corresponds to (for same-net cross-board)
MAX_TO_DISPLAY = {"tiny": "tiny", "fast": "fast",
                  "big_4bit": "big", "big_8bit": "big"}