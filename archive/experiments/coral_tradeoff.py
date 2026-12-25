"""
Coral tradeoff models (CIFAR-10), normalized IN THE DATA PIPELINE (no in-model Normalization
layer -> fixes the tfmot/edgetpu issue). Plain convs only (Edge-TPU + tfmot friendly).
  coral_accuracy : large deep+wide net -> best accuracy (uses Coral's headroom)
  coral_latency  : small net -> low latency / few ops
Each: float -> INT8 PTQ -> accuracy + size. Results to results/coral/coral_tradeoff_results.json.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
import json, pathlib, numpy as np
import tensorflow as tf
from tensorflow import keras
L = keras.layers
OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "coral"; OUT.mkdir(parents=True, exist_ok=True)

(xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()
xtr = xtr.astype("float32") / 255.0; xte = xte.astype("float32") / 255.0
ytr = ytr.flatten(); yte = yte.flatten()
mean = xtr.mean((0, 1, 2), keepdims=True); std = xtr.std((0, 1, 2), keepdims=True)
xtr = (xtr - mean) / std; xte = (xte - mean) / std          # standardize in pipeline
AUTOTUNE = tf.data.AUTOTUNE


def _aug(img, y):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.resize_with_crop_or_pad(img, 40, 40)
    return tf.image.random_crop(img, [32, 32, 3]), y
def train_ds(bs=128):
    return (tf.data.Dataset.from_tensor_slices((xtr, ytr)).shuffle(10000)
            .map(_aug, AUTOTUNE).batch(bs).prefetch(AUTOTUNE))
test_ds = tf.data.Dataset.from_tensor_slices((xte, yte)).batch(256)


def cbr(x, w):
    x = L.Conv2D(w, 3, padding="same", use_bias=False)(x); x = L.BatchNormalization()(x)
    return L.ReLU()(x)
def build(widths, blocks, drop, name):
    inp = L.Input((32, 32, 3)); x = inp
    for w in widths:
        for _ in range(blocks):
            x = cbr(x, w)
        x = L.MaxPooling2D(2)(x)
        if drop:
            x = L.Dropout(drop)(x)
    x = L.GlobalAveragePooling2D()(x)
    return keras.Model(inp, L.Dense(10)(x), name=name)
def macs(m):
    t = 0
    for l in m.layers:
        if isinstance(l, L.Conv2D):
            k = l.kernel_size[0] * l.kernel_size[1]
            t += k * int(l.input.shape[-1]) * l.filters * int(l.output.shape[1]) * int(l.output.shape[2])
        elif isinstance(l, L.Dense):
            t += int(l.input.shape[-1]) * l.units
    return int(t)
def fit(m, epochs, lr=0.1):
    steps = int(np.ceil(len(xtr) / 128))
    sched = keras.optimizers.schedules.CosineDecay(lr, epochs * steps)
    m.compile(optimizer=keras.optimizers.SGD(sched, momentum=0.9, nesterov=True, weight_decay=5e-4),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    m.fit(train_ds(), validation_data=test_ds, epochs=epochs, verbose=2)
def int8(m, name):
    idx = np.random.choice(len(xtr), 300, replace=False)
    def rep():
        for i in idx: yield [xtr[i:i+1].astype("float32")]
    c = tf.lite.TFLiteConverter.from_keras_model(m); c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep; c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    b = c.convert(); (OUT / f"{name}.tflite").write_bytes(b); return b
def acc8(b):
    it = tf.lite.Interpreter(model_content=b); it.allocate_tensors()
    inp = it.get_input_details()[0]; o = it.get_output_details()[0]; s, z = inp["quantization"]; c = 0
    for i in range(len(xte)):
        x = np.round(xte[i:i+1] / s + z).astype(np.int8)
        it.set_tensor(inp["index"], x); it.invoke(); c += int(np.argmax(it.get_tensor(o["index"])[0]) == yte[i])
    return c / len(xte)


R = {}
for name, m in [("coral_accuracy", build([96, 192, 384], 2, 0.3, "coral_accuracy")),
                ("coral_latency",  build([16, 32, 64], 1, 0.1, "coral_latency"))]:
    print(f"=== {name}: params={m.count_params():,}  MMAC={macs(m)/1e6:.1f} ===", flush=True)
    fit(m, 150)
    fa = float(m.evaluate(test_ds, verbose=0)[1]); pa = acc8(int8(m, name))
    m.save(OUT / f"{name}.keras")
    R[name] = {"params": int(m.count_params()), "mmac": round(macs(m)/1e6, 1),
               "float": round(fa, 4), "ptq_int8": round(pa, 4),
               "tflite_kb": round((OUT / f"{name}.tflite").stat().st_size / 1024, 1)}
    (OUT / "coral_tradeoff_results.json").write_text(json.dumps(R, indent=2))
    print(name, R[name], flush=True)
print("=== CORAL TRADEOFF DONE ===", json.dumps(R, indent=2))
