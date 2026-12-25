"""
A1_vgg_ref  -  the REFERENCE common-model: 3 VGG stages, BN, Global-Avg-Pool head.
Also the base architecture for the whole B-series (B1..B7), which change ONE training
knob each (see notes at the bottom).

Run-1 result: float 0.741 / INT8 0.737   |   95,217 params   |   92 KB @8-bit   |   10.3 MMAC
MAX78000: PASS (lots of headroom). Target: BOTH boards (the "common" model).

Design idea: each stage doubles channels (32->64->128) while pooling halves the spatial size
(32->16->8->4). Global Average Pooling then collapses each of the 128 channels to a single
number, so the final classifier sees only 128 inputs (vs 4096 in the baseline) -> tiny, and
well under the MAX78000's FC<=1024 limit. This is why A1 has ~95K params while A0 had ~546K,
despite A1 being "deeper".
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def conv_bn_relu(x, w):
    x = layers.Conv2D(w, 3, padding="same", use_bias=False)(x)   # bias folded into BN
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def build():
    inp = layers.Input((32, 32, 3))                  # -> (32,32,3)
    x = layers.Normalization(axis=-1)(inp)           # standardize  [7]

    # stage 1: 32 channels
    x = conv_bn_relu(x, 32)                          # -> (32,32,32)  [864 conv + 128 BN]
    x = layers.MaxPooling2D(2)(x)                    # -> (16,16,32)
    x = layers.Dropout(0.2)(x)

    # stage 2: 64 channels
    x = conv_bn_relu(x, 64)                          # -> (16,16,64)  [18,432 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,64)
    x = layers.Dropout(0.2)(x)

    # stage 3: 128 channels
    x = conv_bn_relu(x, 128)                         # -> (8,8,128)   [73,728 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,128)
    x = layers.Dropout(0.2)(x)

    x = layers.GlobalAveragePooling2D()(x)           # -> (128,)  average each channel
    out = layers.Dense(10)(x)                        # -> (10,) logits  [1,290]
    return models.Model(inp, out, name="A1_vgg_ref")


if __name__ == "__main__":
    build().summary()

# ---------------------------------------------------------------------------
# B-series = THIS architecture, one change each (isolates each technique):
#   B1_no_bn      : remove the 3 BatchNormalization layers (Conv has bias instead)
#   B2_no_aug     : identical model; just train WITHOUT data augmentation
#   B3_no_dropout : remove the 3 Dropout layers
#   B4_l2         : identical model; add L2(1e-4) weight penalty during training
#   B5_l1         : identical model; add L1(1e-5) weight penalty (sparsity)
#   B6_sgd        : identical model; optimizer = SGD+momentum (instead of Adam)
#   B7_avgpool    : replace MaxPooling2D with AveragePooling2D
# At 35 epochs the regularized variants (aug/dropout) looked WORSE because they slow early
# convergence; they pay off with longer training (that's what run 2 tests).
# ---------------------------------------------------------------------------
