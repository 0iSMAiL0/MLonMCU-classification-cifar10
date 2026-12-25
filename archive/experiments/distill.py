"""
distill.py - knowledge distillation (PREPARED; run after a teacher is trained).

A large teacher (e.g. E0_coral_mobilenetish, or a wide VGG) supervises a small
MAX78000-legal student via soft targets:
    loss = alpha * CE(labels, student) + (1-alpha) * T^2 * KL(softmax(teacher/T) || softmax(student/T))

Usage (later):
    python experiments/distill.py --teacher results/models/E0_coral_mobilenetish.keras \
        --student A1_vgg_ref --name KD_A1_from_E0 --epochs 120 --alpha 0.3 --T 4
"""
import sys, pathlib, argparse, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import tensorflow as tf
import keras
import common
import run_experiment as R
import campaign as C


class Distiller(keras.Model):
    def __init__(self, student, teacher, alpha=0.3, T=4.0):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.teacher.trainable = False
        self.alpha = alpha
        self.T = T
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
            t_soft = tf.nn.softmax(t_logits / self.T)
            s_soft = tf.nn.softmax(s_logits / self.T)
            kd = self.kl(t_soft, s_soft) * (self.T ** 2)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True, help="campaign experiment name to use as student arch")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--optimizer", default="sgd")
    args = ap.parse_args()

    common.setup(verbose=True)
    data = common.load_cifar10(val_size=5000)        # 45k/5k/10k split
    norm = common.make_norm_layer(data["x_train"])
    train_ds = common.make_train_ds(data, batch=128, augment=True)
    val_ds   = common.make_eval_ds(data["x_val"], data["y_val"], 256)
    test_ds  = common.make_eval_ds(data["x_test"], data["y_test"], 256)

    teacher = keras.models.load_model(args.teacher)
    student_cfg = C.by_name([args.student])[0]
    student = R._build(student_cfg, norm)

    steps = int(np.ceil(len(data["x_train"]) / 128))
    lr = tf.keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=args.epochs * steps)
    opt = (tf.keras.optimizers.SGD(lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
           if args.optimizer == "sgd" else tf.keras.optimizers.Adam(lr))
    dist = Distiller(student, teacher, alpha=args.alpha, T=args.T)
    dist.compile(optimizer=opt)

    t0 = time.time()
    hist = dist.fit(train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2)
    train_time = time.time() - t0

    _, test_acc = dist.evaluate(test_ds, verbose=0)   # final number on untouched test
    rep = common.analyze_model(student, name=args.name)
    out_tfl = common.MODELS / f"{args.name}_int8.tflite"
    tfl = common.to_int8_tflite(student, data["x_train"], out_path=str(out_tfl))
    int8_acc = common.eval_tflite(tfl, data["x_test"], data["y_test"])
    student.save(common.MODELS / f"{args.name}.keras")

    common.log_experiment(args.name, rep, family="distill", epochs=args.epochs,
                          test_acc_float=float(test_acc), test_acc_int8=int8_acc,
                          tflite_kb=len(tfl) / 1024,
                          notes=f"KD from {pathlib.Path(args.teacher).stem} alpha={args.alpha} T={args.T}",
                          extra={"train_time_s": round(train_time, 1)})
    print(rep.summary())
    print(f"  -> float={test_acc:.4f} | int8={int8_acc:.4f} | {train_time:.0f}s")


if __name__ == "__main__":
    main()
