"""
C4_flatten_ok  -  a Flatten-head model deliberately sized to STAY legal on the MAX78000.

Run-1 result: float 0.751 / INT8 0.749   |   67,057 params   |   65 KB @8-bit   |   8.0 MMAC
MAX78000: PASS, but exactly at the edge: Flatten produces 4*4*64 = 1024 inputs = the FC limit.
Target: both boards.

Purpose: a paired demo with C5 (m_C5_vgg_flatten_fail.py). Same idea, but the last stage has
only 64 channels so 4x4x64 = 1024 -> just legal. Note the Dense head is now the biggest single
block (1024*10 ... small here because only 10 classes), and accuracy is lower than the GAP nets
because the final map is small.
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
    x = layers.Dropout(0.3)(x)

    x = conv_bn_relu(x, 64)                          # -> (16,16,64)  [18,432 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,64)
    x = layers.Dropout(0.3)(x)

    x = conv_bn_relu(x, 64)                          # -> (8,8,64)    [36,864 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,64)
    x = layers.Dropout(0.3)(x)

    x = layers.Flatten()(x)                          # -> (1024,)  4*4*64 = 1024  (== MAX78000 FC limit)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [10,250]
    return models.Model(inp, out, name="C4_flatten_ok")


if __name__ == "__main__":
    build().summary()
