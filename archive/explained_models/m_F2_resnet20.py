"""
F2_resnet20  -  NEW in run 2: a ResNet-20-style network, kept MAX78000-LEGAL.

Predicted: ~274,049 params | 265 KB @8-bit | 40.8 MMAC | MAX78000: PASS.
(Accuracy is being measured in run 2.) Target: both boards.

What's a residual block? Instead of  out = f(x),  a ResNet computes  out = ReLU(x + f(x)),
where f = two stacked 3x3 Conv-BN(-ReLU). The "+x" skip connection lets gradients flow through
deep nets and makes them much easier to train -> higher accuracy at depth.

MAX78000 legality of this ResNet:
  * the skip is an element-wise ADD  -> supported on the MAX78000 (add/sub/xor/or).
  * 3x3 / 1x1 convs, stride 1, ReLU   -> supported.
  * downsampling uses MaxPooling (NOT stride-2 conv, which the MAX78000 can't do).
  * when a stage changes channel count, the skip path uses a 1x1 conv to match shapes,
    so the ADD has identical (H,W,C) on both inputs.
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def residual_block(x, width):
    """out = ReLU( shortcut + conv3x3-bn-relu -> conv3x3-bn )."""
    shortcut = x
    y = layers.Conv2D(width, 3, padding="same", use_bias=False)(x)   # 3x3 conv
    y = layers.BatchNormalization()(y); y = layers.ReLU()(y)
    y = layers.Conv2D(width, 3, padding="same", use_bias=False)(y)   # 3x3 conv
    y = layers.BatchNormalization()(y)
    if int(shortcut.shape[-1]) != width:                # channels changed -> project skip with 1x1
        shortcut = layers.Conv2D(width, 1, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    out = layers.Add()([shortcut, y])                   # <-- element-wise residual ADD (MAX78000-legal)
    return layers.ReLU()(out)


def build():
    inp = layers.Input((32, 32, 3))                     # -> (32,32,3)
    x = layers.Normalization(axis=-1)(inp)              # [7]

    # stem
    x = layers.Conv2D(16, 3, padding="same", use_bias=False)(x)  # -> (32,32,16)  [432]
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)     #               [64]

    # stage 0: 3 residual blocks @ 16 channels, 32x32 (no downsample, no projection)
    for _ in range(3):
        x = residual_block(x, 16)                       # -> (32,32,16)

    # stage 1: downsample, then 3 residual blocks @ 32 channels
    x = layers.MaxPooling2D(2)(x)                       # -> (16,16,16)
    x = residual_block(x, 32)                           # -> (16,16,32)  (1st block projects 16->32)
    x = residual_block(x, 32)                           # -> (16,16,32)
    x = residual_block(x, 32)                           # -> (16,16,32)

    # stage 2: downsample, then 3 residual blocks @ 64 channels
    x = layers.MaxPooling2D(2)(x)                       # -> (8,8,32)
    x = residual_block(x, 64)                           # -> (8,8,64)   (1st block projects 32->64)
    x = residual_block(x, 64)                           # -> (8,8,64)
    x = residual_block(x, 64)                           # -> (8,8,64)

    x = layers.Dropout(0.1)(x)
    x = layers.GlobalAveragePooling2D()(x)              # -> (64,)
    out = layers.Dense(10)(x)                           # -> (10,) logits  [650]
    return models.Model(inp, out, name="F2_resnet20")


if __name__ == "__main__":
    build().summary()
