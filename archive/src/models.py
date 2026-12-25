"""
models.py - model builders for the CIFAR-10 -> MCU project.

Two builders:
  build_vgg(...)        : VGG-style net using ONLY MAX78000-legal ops
                          (3x3 conv stride1, ReLU, BN[folded], max/avg pool,
                          FC<=1024). This is the family for the COMMON model.
  build_mobilenetish(..): depthwise-separable net for the Coral-ONLY big model
                          (depthwise conv is NOT supported on MAX78000).

All nets output LOGITS (use SparseCategoricalCrossentropy(from_logits=True)).
A normalization layer (per-channel standardization) can be passed as the first
layer so it folds into conv-1 at int8 time.
"""
from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import layers, models


def build_vgg(name, widths, blocks=1, head="gap", dense=0, use_bn=True,
              dropout=0.0, l2=0.0, l1=0.0, pool="max",
              norm_layer=None, input_shape=(32, 32, 3), n_classes=10):
    """VGG-style, MAX78000-legal.
      widths : channels per stage, e.g. [32,64,128] -> 3 pools -> 4x4 maps
      blocks : 3x3 conv-bn-relu repeats per stage before pooling
      head   : 'gap' (GlobalAvgPool) or 'flatten'
      dense  : optional hidden FC width after the head (0 = none)
    """
    reg = None
    if l2 or l1:
        reg = tf.keras.regularizers.L1L2(l1=l1, l2=l2)
    Pool = layers.MaxPooling2D if pool == "max" else layers.AveragePooling2D

    inp = layers.Input(shape=input_shape)
    x = norm_layer(inp) if norm_layer is not None else inp
    for w in widths:
        for _ in range(blocks):
            x = layers.Conv2D(w, 3, padding="same", use_bias=not use_bn,
                              kernel_regularizer=reg)(x)
            if use_bn:
                x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = Pool(2)(x)
        if dropout:
            x = layers.Dropout(dropout)(x)

    if head == "gap":
        x = layers.GlobalAveragePooling2D()(x)
    else:
        x = layers.Flatten()(x)
    if dense:
        x = layers.Dense(dense, use_bias=not use_bn, kernel_regularizer=reg)(x)
        if use_bn:
            x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        if dropout:
            x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes)(x)          # logits
    return models.Model(inp, out, name=name)


def build_mobilenetish(name, stem=32, widths=(64, 128, 256), blocks=1,
                       dropout=0.0, norm_layer=None,
                       input_shape=(32, 32, 3), n_classes=10):
    """Depthwise-separable net for the Coral big model (NOT MAX78000-legal)."""
    inp = layers.Input(shape=input_shape)
    x = norm_layer(inp) if norm_layer is not None else inp
    x = layers.Conv2D(stem, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    for w in widths:
        for _ in range(blocks):
            x = layers.SeparableConv2D(w, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
        if dropout:
            x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(n_classes)(x)
    return models.Model(inp, out, name=name)


def build_resnet(name, stem=16, stages=((16, 2), (32, 2), (64, 2)), dropout=0.0,
                 l2=0.0, norm_layer=None, input_shape=(32, 32, 3), n_classes=10):
    """ResNet-style net using ONLY MAX78000-legal ops:
       3x3/1x1 conv stride1, BN(folded), ReLU, element-wise Add (skip), MaxPool
       (downsample, since strided conv is illegal), GAP, FC.
       stages = tuple of (width, n_blocks); channels grow, spatial halves per stage."""
    reg = tf.keras.regularizers.L2(l2) if l2 else None
    inp = layers.Input(shape=input_shape)
    x = norm_layer(inp) if norm_layer is not None else inp
    x = layers.Conv2D(stem, 3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    for si, (width, nblocks) in enumerate(stages):
        for b in range(nblocks):
            if si > 0 and b == 0:
                x = layers.MaxPooling2D(2)(x)        # downsample between stages
            shortcut = x
            y = layers.Conv2D(width, 3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
            y = layers.BatchNormalization()(y)
            y = layers.ReLU()(y)
            y = layers.Conv2D(width, 3, padding="same", use_bias=False, kernel_regularizer=reg)(y)
            y = layers.BatchNormalization()(y)
            if int(shortcut.shape[-1]) != width:     # 1x1 projection to match channels
                shortcut = layers.Conv2D(width, 1, padding="same", use_bias=False,
                                         kernel_regularizer=reg)(shortcut)
                shortcut = layers.BatchNormalization()(shortcut)
            x = layers.Add()([shortcut, y])
            x = layers.ReLU()(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(n_classes)(x)
    return models.Model(inp, out, name=name)


def reproduce_baseline(norm_layer=None, input_shape=(32, 32, 3), n_classes=10):
    """The user's original architecture (augmentation removed from the graph).
    NOTE: flatten -> Dense(128) has 4096 inputs => violates MAX78000 FC<=1024."""
    inp = layers.Input(shape=input_shape)
    x = norm_layer(inp) if norm_layer is not None else inp
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.2)(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.3)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x); x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes)(x)
    return models.Model(inp, out, name="baseline_original")
