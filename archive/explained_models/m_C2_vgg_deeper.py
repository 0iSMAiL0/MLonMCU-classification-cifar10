"""
C2_deeper  -  A1's widths (32->64->128) but TWO conv layers per stage (deeper).
Also the shape used by F1_vgg_deep (retrained 200 ep, SGD) and F5_KD (trained by distillation).

Run-1 result: float 0.863 / INT8 0.862   |   289,649 params   |   281 KB @8-bit   |   38.6 MMAC
MAX78000: PASS.  ===> BEST MAX78000-LEGAL MODEL of run 1, and our common-model front-runner.
Target: both boards.

Why it wins: stacking two 3x3 convs before each pool gives a larger receptive field and more
nonlinearity per stage. It beat the wider C1 (375K) by +5 points with FEWER parameters.
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def conv_bn_relu(x, w):
    x = layers.Conv2D(w, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def build():
    inp = layers.Input((32, 32, 3))                  # -> (32,32,3)
    x = layers.Normalization(axis=-1)(inp)           # [7]

    # stage 1: two 32-ch convs
    x = conv_bn_relu(x, 32)                          # -> (32,32,32)  [864 + 128]
    x = conv_bn_relu(x, 32)                          # -> (32,32,32)  [9,216 + 128]
    x = layers.MaxPooling2D(2)(x)                    # -> (16,16,32)
    x = layers.Dropout(0.3)(x)

    # stage 2: two 64-ch convs
    x = conv_bn_relu(x, 64)                          # -> (16,16,64)  [18,432 + 256]
    x = conv_bn_relu(x, 64)                          # -> (16,16,64)  [36,864 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,64)
    x = layers.Dropout(0.3)(x)

    # stage 3: two 128-ch convs
    x = conv_bn_relu(x, 128)                         # -> (8,8,128)   [73,728 + 512]
    x = conv_bn_relu(x, 128)                         # -> (8,8,128)   [147,456 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,128)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling2D()(x)           # -> (128,)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [1,290]
    return models.Model(inp, out, name="C2_deeper")


if __name__ == "__main__":
    build().summary()
