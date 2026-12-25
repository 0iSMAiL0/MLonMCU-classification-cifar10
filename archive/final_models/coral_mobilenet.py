"""
E0_coral_mobilenetish  -  a MobileNet-style net using DEPTHWISE-SEPARABLE convolutions.
Also the shape used by F4_coral_mobilenet (retrained 200 ep; our distillation teacher).

Run-1 result: float 0.886 / INT8 0.886   |   142,225 params   |   135 KB @8-bit   |  ONLY 0.9 MMAC
MAX78000: FAIL -> SeparableConv2D is NOT supported (MAX78000 does standard conv only).
Target: CORAL ONLY (the Edge TPU is literally optimized for MobileNets).

Key idea - a SeparableConv2D = depthwise conv (one 3x3 filter PER channel, spatial mixing) then
a 1x1 pointwise conv (channel mixing). That factorization slashes compute: this net reaches
88.6% with just 0.9 MMAC (vs ~39 MMAC for the plain-conv C1/C2). Great for Coral; impossible
on the MAX78000, which is the cleanest illustration of why we need two different models.
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def sep_bn_relu(x, w):
    x = layers.SeparableConv2D(w, 3, padding="same", use_bias=False)(x)   # depthwise 3x3 + pointwise 1x1
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def build():
    inp = layers.Input((32, 32, 3))                  # -> (32,32,3)
    x = layers.Normalization(axis=-1)(inp)           # [7]

    # standard-conv stem (depthwise on a 3-channel input would be too weak)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)  # -> (32,32,32)  [864]
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)     #               [128]

    # stage 1: 64 ch (two separable blocks)  depthwise(3x3) + pointwise(1x1)
    x = sep_bn_relu(x, 64)                           # -> (32,32,64)  [288 dw + 2,048 pw + 256 BN]
    x = sep_bn_relu(x, 64)                           # -> (32,32,64)  [576 + 4,096 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (16,16,64)
    x = layers.Dropout(0.1)(x)

    # stage 2: 128 ch
    x = sep_bn_relu(x, 128)                          # -> (16,16,128) [576 + 8,192 + 512]
    x = sep_bn_relu(x, 128)                          # -> (16,16,128) [1,152 + 16,384 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,128)
    x = layers.Dropout(0.1)(x)

    # stage 3: 256 ch
    x = sep_bn_relu(x, 256)                          # -> (8,8,256)   [1,152 + 32,768 + 1,024]
    x = sep_bn_relu(x, 256)                          # -> (8,8,256)   [2,304 + 65,536 + 1,024]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,256)
    x = layers.Dropout(0.1)(x)

    x = layers.GlobalAveragePooling2D()(x)           # -> (256,)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [2,570]
    return models.Model(inp, out, name="E0_coral_mobilenetish")


if __name__ == "__main__":
    build().summary()
