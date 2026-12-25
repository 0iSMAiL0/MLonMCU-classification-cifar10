"""
C5_flatten_fail  -  the SAME idea as C4 but the last stage has 128 channels, which breaks the
MAX78000's FC input limit. Included on purpose to demonstrate the constraint.

Run-1 result: float 0.779 / INT8 0.776   |   114,417 params   |   111 KB @8-bit   |   10.3 MMAC
MAX78000: FAIL -> Flatten produces 4*4*128 = 2048 inputs > 1024 FC limit. Target: Coral only.

Takeaway: weight memory (111 KB) is fine, but a single dimension rule (FC<=1024) disqualifies it.
The fix is either fewer channels in the last stage (C4) or a Global-Avg-Pool head (A1/C2),
which is why we default to GAP for the common model.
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

    x = conv_bn_relu(x, 128)                         # -> (8,8,128)   [73,728 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,128)
    x = layers.Dropout(0.3)(x)

    x = layers.Flatten()(x)                          # -> (2048,)  4*4*128 = 2048  (> MAX78000 1024 -> ILLEGAL)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [20,490]
    return models.Model(inp, out, name="C5_flatten_fail")


if __name__ == "__main__":
    build().summary()
