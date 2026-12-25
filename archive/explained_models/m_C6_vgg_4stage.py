"""
C6_4stage  -  FOUR stages (32->64->128->128), one conv each, so the map shrinks 32->16->8->4->2.

Run-1 result: float 0.808 / INT8 0.805   |   243,185 params   |   236 KB @8-bit   |   12.7 MMAC
MAX78000: PASS. Target: both boards.

Why we tried it: more pooling = more downsampling = cheaper compute (only 12.7 MMAC). But the
extra downsampling to a 2x2 map didn't help accuracy vs the deeper-per-stage C2 (which keeps a
larger 4x4 map). Useful data point: depth-within-a-stage > more-downsampling-stages here.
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

    x = conv_bn_relu(x, 32)                          # -> (32,32,32)  [864 + 128]
    x = layers.MaxPooling2D(2)(x)                    # -> (16,16,32)
    x = layers.Dropout(0.25)(x)

    x = conv_bn_relu(x, 64)                          # -> (16,16,64)  [18,432 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,64)
    x = layers.Dropout(0.25)(x)

    x = conv_bn_relu(x, 128)                         # -> (8,8,128)   [73,728 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,128)
    x = layers.Dropout(0.25)(x)

    x = conv_bn_relu(x, 128)                         # -> (4,4,128)   [147,456 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (2,2,128)
    x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)           # -> (128,)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [1,290]
    return models.Model(inp, out, name="C6_4stage")


if __name__ == "__main__":
    build().summary()
