"""
A0_baseline_orig  -  YOUR ORIGINAL network (augmentation removed from the graph).

Run-1 result: float 0.779 / INT8 0.771   |   546,001 params   |   532 KB @8-bit   |   6.1 MMAC
MAX78000: FAIL on TWO counts -> (1) Flatten->Dense has 4096 inputs (limit is 1024),
                                (2) weights 532 KB > 432 KB budget.
Target if fixed: Coral only.

Why it's instructive: it's a "classic" small CNN, but the Flatten->Dense(128) head is what
makes most CIFAR CNNs both huge (524 K of the 546 K params live in that one Dense!) and
MAX78000-illegal. Replacing Flatten+Dense with Global Average Pooling is the single biggest
fix (see m_A1_vgg_3stage_gap.py).
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def build():
    inp = layers.Input((32, 32, 3))                       # -> (32,32,3)
    x = layers.Normalization(axis=-1)(inp)                # per-channel standardize  [7]

    # --- conv block 1 (note: original uses activation='relu' INSIDE conv + a bias) ---
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)   # -> (32,32,32) [896]
    x = layers.BatchNormalization()(x)                    # -> (32,32,32) [128]
    x = layers.MaxPooling2D(2)(x)                         # -> (16,16,32)
    x = layers.Dropout(0.2)(x)

    # --- conv block 2 ---
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)   # -> (16,16,64) [18,496]
    x = layers.BatchNormalization()(x)                    # -> (16,16,64) [256]
    x = layers.MaxPooling2D(2)(x)                         # -> (8,8,64)
    x = layers.Dropout(0.3)(x)

    # --- dense head: THIS is the problem ---
    x = layers.Flatten()(x)                               # -> (4096,)  8*8*64=4096  (> MAX78000's 1024!)
    x = layers.Dense(128, activation="relu")(x)           # -> (128,)   [524,416]  <-- 96% of all params
    x = layers.BatchNormalization()(x)                    # -> (128,)   [512]
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(10)(x)                             # -> (10,) logits  [1,290]
    return models.Model(inp, out, name="A0_baseline_orig")


if __name__ == "__main__":
    build().summary()
