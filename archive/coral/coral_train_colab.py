"""
coral_train_colab.py — train + INT8-quantize the full Coral model set on Google Colab.

Produces, for every model: a best-val Keras checkpoint, a fully-INT8 .tflite
(edgetpu_compiler-ready), and an entry in results.json (float + INT8 accuracy,
params, MMAC, tflite size). Robust to disconnects: a ModelCheckpoint saves the
best epoch continuously, and finished models are skipped on re-run.

USAGE (Colab) -- see README_COLAB.md for the full walkthrough:
    !python coral_train_colab.py --models all --epochs 150 --out /content/drive/MyDrive/coral_out
    # or a subset:
    !python coral_train_colab.py --models F4_big,F4_small --epochs 150 --out ...

Normalization is done IN THE PIPELINE (no in-model Normalization layer) so the
INT8 graph is fully quantizable for the Edge TPU.
"""
import argparse, json, os, pathlib, sys
import numpy as np
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coral_models import BUILDERS, KD_PAIRS, macs

AUTOTUNE = tf.data.AUTOTUNE


# ----------------------------------------------------------------- data
def load_data(standardize=True):
    """CIFAR-10 in [0,1]. If standardize, also per-channel (x-mean)/std (TRAIN
    stats, no leakage). The NON-standardized [0,1] path makes the exported INT8
    model take plain pixels (scale=1/255, zp=-128 => board byte = pixel-128),
    so a raw camera frame feeds in with no preprocessing — the deployment-
    friendly variant we compare against in the slides."""
    (xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()
    xtr = xtr.astype("float32") / 255.0
    xte = xte.astype("float32") / 255.0
    ytr, yte = ytr.flatten(), yte.flatten()
    if standardize:
        mean = xtr.mean((0, 1, 2), keepdims=True)
        std = xtr.std((0, 1, 2), keepdims=True)
        xtr = (xtr - mean) / std
        xte = (xte - mean) / std
        return (xtr, ytr), (xte, yte), (mean, std)
    return (xtr, ytr), (xte, yte), (None, None)


def augment(img, y):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.resize_with_crop_or_pad(img, 40, 40)
    img = tf.image.random_crop(img, [32, 32, 3])
    return img, y


def make_ds(x, y, bs, training):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(10000).map(augment, AUTOTUNE)
    return ds.batch(bs).prefetch(AUTOTUNE)


# ----------------------------------------------------------------- KD
class Distiller(keras.Model):
    """loss = alpha*CE(y,student) + (1-alpha)*T^2*KL(softmax(teacher/T)||softmax(student/T))"""
    def __init__(self, student, teacher, alpha=0.3, T=4.0):
        super().__init__()
        self.student, self.teacher = student, teacher
        self.teacher.trainable = False
        self.alpha, self.T = alpha, T
        self.ce = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.kl = keras.losses.KLDivergence()
        self.acc = keras.metrics.SparseCategoricalAccuracy(name="accuracy")

    def call(self, x, training=False):
        return self.student(x, training=training)

    def train_step(self, data):
        x, y = data
        t_logits = self.teacher(x, training=False)
        with tf.GradientTape() as tape:
            s_logits = self.student(x, training=True)
            ce = self.ce(y, s_logits)
            kd = self.kl(tf.nn.softmax(t_logits / self.T),
                         tf.nn.softmax(s_logits / self.T)) * (self.T ** 2)
            loss = self.alpha * ce + (1.0 - self.alpha) * kd
        g = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(g, self.student.trainable_variables))
        self.acc.update_state(y, s_logits)
        return {"loss": loss, "ce": ce, "kd": kd, "accuracy": self.acc.result()}

    def test_step(self, data):
        x, y = data
        s_logits = self.student(x, training=False)
        self.acc.update_state(y, s_logits)
        return {"loss": self.ce(y, s_logits), "accuracy": self.acc.result()}


# ----------------------------------------------------------------- train / quant
def compile_sgd(model, epochs, steps, lr=0.1):
    sched = keras.optimizers.schedules.CosineDecay(lr, epochs * steps)
    model.compile(
        optimizer=keras.optimizers.SGD(sched, momentum=0.9, nesterov=True, weight_decay=5e-4),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"])


def to_int8(model, xrep, out_path):
    """Full INT8 PTQ (weights+activations int8, int8 in/out) -> edgetpu-ready tflite."""
    idx = np.random.choice(len(xrep), 300, replace=False)
    def rep():
        for i in idx:
            yield [xrep[i:i + 1].astype("float32")]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    b = c.convert()
    pathlib.Path(out_path).write_bytes(b)
    return b


def eval_int8(b, xte, yte):
    it = tf.lite.Interpreter(model_content=b); it.allocate_tensors()
    inp = it.get_input_details()[0]; o = it.get_output_details()[0]
    s, z = inp["quantization"]; correct = 0
    for i in range(len(xte)):
        q = np.round(xte[i:i + 1] / s + z).astype(np.int8)
        it.set_tensor(inp["index"], q); it.invoke()
        correct += int(np.argmax(it.get_tensor(o["index"])[0]) == yte[i])
    return correct / len(xte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all",
                    help="'all', or comma list incl. KD names "
                         "(F4_big,F4_small,common_vgg,fast_vgg,F4_coral_mobilenet,"
                         "F6_coral_big,KD1_F4small_from_F4big,KD2_fast_from_F6)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--out", default="coral_out", help="output dir (use a Drive path on Colab)")
    ap.add_argument("--no-standardize", action="store_true",
                    help="train on plain [0,1] pixels (no per-channel mean/std). "
                         "Exported INT8 then takes raw pixels (board byte=pixel-128), "
                         "so a camera frame feeds in with no preprocessing. Use a "
                         "SEPARATE --out (e.g. coral_out_raw) to not mix with the "
                         "standardized models.")
    args = ap.parse_args()

    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    tfl_dir = out / "tflite"; tfl_dir.mkdir(exist_ok=True)
    hist_dir = out / "history"; hist_dir.mkdir(exist_ok=True)
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    standardize = not args.no_standardize
    print(f"input preprocessing: {'standardized (x-mean)/std' if standardize else 'PLAIN [0,1] (raw-friendly)'}")
    (xtr, ytr), (xte, yte), _ = load_data(standardize=standardize)
    steps = int(np.ceil(len(xtr) / args.bs))
    train_ds = make_ds(xtr, ytr, args.bs, True)
    test_ds = make_ds(xte, yte, args.bs, False)

    # resolve which models to run
    base_all = list(BUILDERS.keys())
    kd_all = list(KD_PAIRS.keys())
    if args.models == "all":
        todo = base_all + kd_all
    else:
        todo = [m.strip() for m in args.models.split(",")]

    def finalize(name, model):
        fa = float(model.evaluate(test_ds, verbose=0)[1])
        b = to_int8(model, xtr, tfl_dir / f"{name}_int8.tflite")
        ia = eval_int8(b, xte, yte)
        results[name] = {
            "params": int(model.count_params()),
            "mmac": round(macs(model) / 1e6, 2),
            "float_acc": round(fa, 4),
            "int8_acc": round(ia, 4),
            "tflite_kb": round((tfl_dir / f"{name}_int8.tflite").stat().st_size / 1024, 1),
        }
        res_path.write_text(json.dumps(results, indent=2))
        print(f"[done] {name}: float {fa:.4f}  INT8 {ia:.4f}  "
              f"({results[name]['params']:,} p, {results[name]['mmac']} MMAC)", flush=True)

    # ---- base models
    for name in [m for m in todo if m in BUILDERS]:
        if name in results and (ckpt_dir / f"{name}.keras").exists():
            print(f"[skip] {name} already done"); continue
        print(f"\n=== TRAIN {name} ===", flush=True)
        model = BUILDERS[name]()
        print(f"  params={model.count_params():,}  MMAC={macs(model)/1e6:.2f}")
        compile_sgd(model, args.epochs, steps)
        cb = keras.callbacks.ModelCheckpoint(
            ckpt_dir / f"{name}.keras", monitor="val_accuracy",
            save_best_only=True, mode="max", verbose=0)
        csv_cb = keras.callbacks.CSVLogger(hist_dir / f"{name}_history.csv")
        model.fit(train_ds, validation_data=test_ds, epochs=args.epochs,
                  callbacks=[cb, csv_cb], verbose=2)
        # reload best-val weights before quantizing
        model = keras.models.load_model(ckpt_dir / f"{name}.keras")
        finalize(name, model)

    # ---- KD models (need trained teachers)
    for name in [m for m in todo if m in KD_PAIRS]:
        if name in results and (ckpt_dir / f"{name}.keras").exists():
            print(f"[skip] {name} already done"); continue
        s_name, t_name = KD_PAIRS[name]
        t_ckpt = ckpt_dir / f"{t_name}.keras"
        if not t_ckpt.exists():
            print(f"[wait] {name}: teacher {t_name} not trained yet — train it first "
                  f"(run with --models {t_name}). Skipping."); continue
        print(f"\n=== DISTILL {name}: {s_name} <- {t_name} ===", flush=True)
        student = BUILDERS[s_name]()
        # Compile the student so it is a complete, saveable/reloadable model.
        student.compile(optimizer="sgd",
                        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                        metrics=["accuracy"])
        teacher = keras.models.load_model(t_ckpt)
        dist = Distiller(student, teacher, alpha=args.alpha, T=args.T)
        sched = keras.optimizers.schedules.CosineDecay(0.1, args.epochs * steps)
        dist.compile(optimizer=keras.optimizers.SGD(sched, momentum=0.9, nesterov=True,
                                                    weight_decay=5e-4))
        # checkpoint the STUDENT (Distiller isn't directly saveable as a clean graph)
        best = {"acc": -1.0}
        class SaveStudent(keras.callbacks.Callback):
            def on_epoch_end(self, ep, logs=None):
                a = logs.get("val_accuracy", 0.0)
                if a > best["acc"]:
                    best["acc"] = a
                    student.save(ckpt_dir / f"{name}.keras")
        csv_cb = keras.callbacks.CSVLogger(hist_dir / f"{name}_history.csv")
        dist.fit(train_ds, validation_data=test_ds, epochs=args.epochs,
                 callbacks=[SaveStudent(), csv_cb], verbose=2)
        student = keras.models.load_model(ckpt_dir / f"{name}.keras")
        finalize(name, student)

    print("\n=== ALL DONE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()