"""
coral_models.py — all architectures for the Coral (Edge TPU) model set.

Eight models total (your spec):
  1. F4_coral_mobilenet   depthwise-separable baseline           (already trained; here for ref)
  2. F6_coral_big         wide+deep plain-conv accuracy ceiling  (already trained; here for ref)
  3. F4_big               deeper/wider separable -> higher acc    NEW
  4. F4_small             slimmer separable -> lower MMAC/latency NEW
  5. common_vgg           the MAX 'common' net (plain conv)       (= F1; Coral<->MAX compare)
  6. fast_vgg             the MAX 'fast' net                      (Coral<->MAX compare)
  7. (KD) F4_small student <- F4_big teacher                      built from #4/#3 + distiller
  8. (KD) fast student    <- F6 teacher                           built from #6/#2 + distiller

IMPORTANT: NO in-model Normalization layer. Input normalization is done in the data
pipeline (see coral_train_colab.py) so the INT8 graph is fully quantizable and
edgetpu_compiler-friendly. All nets output raw logits (from_logits=True).
"""
from tensorflow.keras import layers, models


# ---- building blocks --------------------------------------------------------
def conv_bn_relu(x, w, k=3):
    x = layers.Conv2D(w, k, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def sep_bn_relu(x, w):
    # depthwise 3x3 (spatial, per-channel) + pointwise 1x1 (channel mix)
    x = layers.SeparableConv2D(w, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def _head(x, name, inp):
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(10)(x)  # logits
    return models.Model(inp, out, name=name)


# ============================================================ reference (#1,#2)
def build_F4():
    """Depthwise-separable [64,128,256]x2, standard-conv stem. ~142K params, ~0.9 MMAC."""
    inp = layers.Input((32, 32, 3)); x = inp
    x = conv_bn_relu(x, 32)                       # stem (separable on 3ch is too weak)
    for w in (64, 128, 256):
        x = sep_bn_relu(x, w); x = sep_bn_relu(x, w)
        x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.1)(x)
    return _head(x, "F4_coral_mobilenet", inp)


def build_F6():
    """Wide+deep plain conv [64,128,256]x2. ~1.15M params, ~153 MMAC. Accuracy ceiling."""
    inp = layers.Input((32, 32, 3)); x = inp
    for w in (64, 128, 256):
        x = conv_bn_relu(x, w); x = conv_bn_relu(x, w)
        x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.3)(x)
    return _head(x, "F6_coral_big", inp)


# ============================================================ NEW separable (#3,#4)
def build_F4_big():
    """Bigger/deeper separable -> push accuracy, same depthwise-separable technique.
    Wider channels [96,192,384] + an extra (3rd) separable block per stage + 1x1 stem 48.
    Still depthwise-separable so it stays Edge-TPU-optimal; MACs grow but stay modest."""
    inp = layers.Input((32, 32, 3)); x = inp
    x = conv_bn_relu(x, 48)                       # slightly wider stem
    for w in (96, 192, 384):
        x = sep_bn_relu(x, w); x = sep_bn_relu(x, w); x = sep_bn_relu(x, w)  # 3 blocks/stage
        x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.15)(x)
    return _head(x, "F4_big", inp)


def build_F4_small():
    """Slimmer separable -> even less MMAC / latency. Narrow [32,64,128], 1 block/stage,
    lean stem 16. The low-latency end of the Coral ladder + the KD student."""
    inp = layers.Input((32, 32, 3)); x = inp
    x = conv_bn_relu(x, 16)                        # lean stem
    for w in (32, 64, 128):
        x = sep_bn_relu(x, w)                      # 1 separable block/stage
        x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.1)(x)
    return _head(x, "F4_small", inp)


# ============================================================ MAX-parity nets (#5,#6)
def build_common_vgg():
    """The MAX 'common' net: deeper VGG [32,64,128] x2 plain convs. ~290K params, ~38.6 MMAC.
    Same architecture deployed on the MAX78000 -> direct Coral<->MAX comparison."""
    inp = layers.Input((32, 32, 3)); x = inp
    for w in (32, 64, 128):
        x = conv_bn_relu(x, w); x = conv_bn_relu(x, w)
        x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.3)(x)
    return _head(x, "common_vgg", inp)


def build_fast_vgg():
    """The MAX 'fast' net: VGG [32,64,128] x1 plain conv. ~94K params, ~10.3 MMAC."""
    inp = layers.Input((32, 32, 3)); x = inp
    for w in (32, 64, 128):
        x = conv_bn_relu(x, w)
        x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.2)(x)
    return _head(x, "fast_vgg", inp)


def build_tiny_vgg():
    """The MAX 'tiny' net: VGG [16,32,64] x1 plain conv (1/4 the channels of fast).
    Same architecture as maxvgg_tiny -> direct Coral<->MAX comparison at the
    smallest size."""
    inp = layers.Input((32, 32, 3)); x = inp
    for w in (16, 32, 64):
        x = conv_bn_relu(x, w)
        x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.2)(x)
    return _head(x, "tiny_vgg", inp)


# ---- registry: name -> builder ---------------------------------------------
BUILDERS = {
    "F4_coral_mobilenet": build_F4,
    "F6_coral_big":       build_F6,
    "F4_big":             build_F4_big,
    "F4_small":           build_F4_small,
    "common_vgg":         build_common_vgg,
    "fast_vgg":           build_fast_vgg,
    "tiny_vgg":           build_tiny_vgg,
}

# Knowledge-distillation pairs: student_name -> teacher_name
KD_PAIRS = {
    "KD1_F4small_from_F4big": ("F4_small", "F4_big"),
    "KD2_fast_from_F6":       ("fast_vgg", "F6_coral_big"),
}


def macs(m):
    """Multiply-accumulate count over Conv/SeparableConv/Dense (the dominant cost)."""
    t = 0
    for l in m.layers:
        cls = l.__class__.__name__
        if cls == "Conv2D":
            k = l.kernel_size[0] * l.kernel_size[1]
            t += k * int(l.input.shape[-1]) * l.filters * \
                 int(l.output.shape[1]) * int(l.output.shape[2])
        elif cls == "SeparableConv2D":
            cin = int(l.input.shape[-1]); cout = l.filters
            h = int(l.output.shape[1]); w = int(l.output.shape[2])
            k = l.kernel_size[0] * l.kernel_size[1]
            t += k * cin * h * w          # depthwise
            t += cin * cout * h * w       # pointwise
        elif cls == "Dense":
            t += int(l.input.shape[-1]) * l.units
    return int(t)


if __name__ == "__main__":
    for name, fn in BUILDERS.items():
        m = fn()
        print(f"{name:22s} params={m.count_params():>9,}  MMAC={macs(m)/1e6:6.2f}")