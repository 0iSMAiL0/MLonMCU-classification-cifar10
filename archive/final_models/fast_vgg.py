"""
fast_vgg  -  the LATENCY-optimized MAX78000 model (lower accuracy, much less compute).

Same 3-stage VGG family as the common model, but only ONE 3x3 conv per stage (this is the
run-1 "A1" architecture). That makes it MUCH cheaper than the common model:

    common_vgg (F1):  38.6 MMAC,  90.4% INT8     <- accuracy-optimized
    fast_vgg       :  10.3 MMAC,  ~87% (expect)  <- ~3.7x fewer ops -> ~3-4x faster on MAX78000

95,217 params | 92 KB @8-bit | MAX78000: PASS (3x3 convs, ReLU, BN-folded, GAP, FC=128).
Target: MAX78000 (and runs on Coral too). Final accuracy comes from the ai8x QAT run.

This is, in effect, the "structured-pruning" answer to latency: fewer channels/convs = fewer
MACs = real speedup, unlike unstructured weight pruning which the MAX78000 cannot exploit.
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def conv_bn_relu(x, w):
    x = layers.Conv2D(w, 3, padding="same", use_bias=False)(x)   # bias folded into BN
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def build():
    inp = layers.Input((32, 32, 3))                  # -> (32,32,3)
    x = layers.Normalization(axis=-1)(inp)           # standardize  [7]

    x = conv_bn_relu(x, 32)                          # -> (32,32,32)  [864 + 128]
    x = layers.MaxPooling2D(2)(x)                    # -> (16,16,32)
    x = layers.Dropout(0.2)(x)

    x = conv_bn_relu(x, 64)                          # -> (16,16,64)  [18,432 + 256]
    x = layers.MaxPooling2D(2)(x)                    # -> (8,8,64)
    x = layers.Dropout(0.2)(x)

    x = conv_bn_relu(x, 128)                         # -> (8,8,128)   [73,728 + 512]
    x = layers.MaxPooling2D(2)(x)                    # -> (4,4,128)
    x = layers.Dropout(0.2)(x)

    x = layers.GlobalAveragePooling2D()(x)           # -> (128,)
    out = layers.Dense(10)(x)                        # -> (10,) logits  [1,290]
    return models.Model(inp, out, name="fast_vgg")


if __name__ == "__main__":
    build().summary()
