"""
C1_wider  -  A1's shape but WIDER stages: 64 -> 128 -> 256 channels (still 1 conv per stage).

Run-1 result: float 0.812 / INT8 0.809   |   374,737 params   |   364 KB @8-bit   |   39.5 MMAC
MAX78000: PASS (uses most of the 432 KB weight budget). Target: both boards.

Lesson from the screening: C1 (wider, 375K) scored LOWER than C2 (deeper, 289K) -> for CIFAR,
adding depth (more conv layers) beats adding width (more channels) at a similar budget.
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

    x = conv_bn_relu(x, 64)                          # -> (32,32,64)   [1,728 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (16,16,64)
    x = layers.Dropout(0.2)(x)

    x = conv_bn_relu(x, 128)                         # -> (16,16,128)  [73,728 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,128)
    x = layers.Dropout(0.2)(x)

    x = conv_bn_relu(x, 256)                         # -> (8,8,256)    [294,912 + 1,024]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,256)
    x = layers.Dropout(0.2)(x)

    x = layers.GlobalAveragePooling2D()(x)           # -> (256,)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [2,570]
    return models.Model(inp, out, name="C1_wider")


if __name__ == "__main__":
    build().summary()
