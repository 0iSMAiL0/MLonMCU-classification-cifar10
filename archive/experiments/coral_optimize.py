"""
Coral / TFLite optimization comparison: float -> PTQ -> QAT -> pruning, on a plain-conv model
(common_vgg), which tfmot can fully quantize/prune (the depthwise mobilenet can't be QAT'd by tfmot).
Self-contained, uses the tf_keras (Keras 2) shim so tensorflow-model-optimization works on TF 2.21.
Outputs INT8 TFLite + accuracies + sizes to results/coral/.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
import json, pathlib, numpy as np
import tensorflow as tf
import tf_keras as keras
import tensorflow_model_optimization as tfmot

L = keras.layers
OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "coral"; OUT.mkdir(parents=True, exist_ok=True)

(xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()
xtr = xtr.astype("float32") / 255.0; xte = xte.astype("float32") / 255.0
ytr = ytr.flatten(); yte = yte.flatten()
AUTOTUNE = tf.data.AUTOTUNE


def _aug(img, y):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.resize_with_crop_or_pad(img, 40, 40)
    return tf.image.random_crop(img, [32, 32, 3]), y


def train_ds(bs=128):
    return (tf.data.Dataset.from_tensor_slices((xtr, ytr)).shuffle(10000)
            .map(_aug, AUTOTUNE).batch(bs).prefetch(AUTOTUNE))
test_ds = tf.data.Dataset.from_tensor_slices((xte, yte)).batch(256)


def build_common_vgg():
    norm = L.Normalization(axis=-1); norm.adapt(xtr)
    inp = L.Input((32, 32, 3)); x = norm(inp)
    for w in [32, 64, 128]:
        for _ in range(2):
            x = L.Conv2D(w, 3, padding="same", use_bias=False)(x)
            x = L.BatchNormalization()(x); x = L.ReLU()(x)
        x = L.MaxPooling2D(2)(x); x = L.Dropout(0.3)(x)
    x = L.GlobalAveragePooling2D()(x)
    return keras.Model(inp, L.Dense(10)(x))


def fit(m, epochs, lr=0.1, opt=None, cbs=None):
    steps = int(np.ceil(len(xtr) / 128))
    sched = keras.optimizers.schedules.CosineDecay(lr, epochs * steps)
    m.compile(optimizer=opt or keras.optimizers.SGD(sched, momentum=0.9, nesterov=True),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    m.fit(train_ds(), validation_data=test_ds, epochs=epochs, callbacks=cbs or [], verbose=2)


def int8_tflite(model, name, qat=False):
    idx = np.random.choice(len(xtr), 300, replace=False)
    def rep():
        for i in idx: yield [xtr[i:i+1].astype("float32")]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    b = c.convert(); (OUT / f"{name}.tflite").write_bytes(b); return b


def acc_int8(b):
    it = tf.lite.Interpreter(model_content=b); it.allocate_tensors()
    inp = it.get_input_details()[0]; o = it.get_output_details()[0]; s, z = inp["quantization"]
    c = 0
    for i in range(len(xte)):
        x = np.round(xte[i:i+1] / s + z).astype(np.int8)
        it.set_tensor(inp["index"], x); it.invoke()
        c += int(np.argmax(it.get_tensor(o["index"])[0]) == yte[i])
    return c / len(xte)


R = {}
print("=== base float train ===")
base = build_common_vgg(); fit(base, 120)
R["float"] = float(base.evaluate(test_ds, verbose=0)[1])
R["ptq_int8"] = acc_int8(int8_tflite(base, "common_vgg_ptq"))
print("float", R["float"], "ptq", R["ptq_int8"])

print("=== QAT fine-tune ===")
qm = tfmot.quantization.keras.quantize_model(base)
fit(qm, 15, opt=keras.optimizers.Adam(1e-4))
R["qat_int8"] = acc_int8(int8_tflite(qm, "common_vgg_qat", qat=True))
print("qat", R["qat_int8"])

for sp in (0.50, 0.75):
    print(f"=== prune {int(sp*100)}% ===")
    pm = tfmot.sparsity.keras.prune_low_magnitude(
        build_common_vgg(),
        pruning_schedule=tfmot.sparsity.keras.ConstantSparsity(sp, begin_step=0, frequency=200))
    pm.set_weights(base.get_weights())  # start from the trained base
    fit(pm, 25, opt=keras.optimizers.Adam(1e-4), cbs=[tfmot.sparsity.keras.UpdatePruningStep()])
    stripped = tfmot.sparsity.keras.strip_pruning(pm)
    nz = int(sum(np.count_nonzero(w) for w in stripped.get_weights()))
    R[f"prune{int(sp*100)}_int8"] = acc_int8(int8_tflite(stripped, f"common_vgg_prune{int(sp*100)}"))
    R[f"prune{int(sp*100)}_nonzero"] = nz
    print(f"prune{int(sp*100)}", R[f"prune{int(sp*100)}_int8"], "nonzero", nz)

(OUT / "coral_results.json").write_text(json.dumps(R, indent=2))
print("=== CORAL DONE ===", json.dumps(R, indent=2))
