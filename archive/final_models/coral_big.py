"""
C3_big  -  wide AND deep: 64->128->256 channels, two conv layers per stage.
Also the shape used by F6_coral_big (retrained 200 ep).

Run-1 result: float 0.901 / INT8 0.902   |   1,150,673 params   |   1120 KB @8-bit   |  152.8 MMAC
MAX78000: FAIL -> 1120 KB > 432 KB budget (would need ~2-bit weights to fit). Target: CORAL ONLY.

This is the accuracy ceiling we found in screening (90%+) and our high-end Coral candidate /
distillation teacher. It is simply too heavy for the MAX78000's weight memory.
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
    x = conv_bn_relu(x, 64)                          # -> (32,32,64)   [36,864 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (16,16,64)
    x = layers.Dropout(0.3)(x)

    x = conv_bn_relu(x, 128)                         # -> (16,16,128)  [73,728 + 512]
    x = conv_bn_relu(x, 128)                         # -> (16,16,128)  [147,456 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,128)
    x = layers.Dropout(0.3)(x)

    x = conv_bn_relu(x, 256)                         # -> (8,8,256)    [294,912 + 1,024]
    x = conv_bn_relu(x, 256)                         # -> (8,8,256)    [589,824 + 1,024]  <- biggest layer
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,256)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling2D()(x)           # -> (256,)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [2,570]
    return models.Model(inp, out, name="C3_big")


if __name__ == "__main__":
    build().summary()
