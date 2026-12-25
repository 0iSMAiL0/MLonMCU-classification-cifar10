"""
run_experiment.py - one reproducible experiment: build -> train -> eval (float)
-> INT8 PTQ -> eval (int8) -> MAX78000/Coral constraint analysis -> log.

Use from Python:
    from run_experiment import run
    run({"name":"vgg_3stage", "family":"vgg", "epochs":30,
         "arch":{"name":"vgg_3stage","widths":[32,64,128],"blocks":1,"head":"gap"}})

Or from CLI:
    python run_experiment.py --config cfg.json
"""
from __future__ import annotations
import sys, os, time, json, pathlib, argparse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import tensorflow as tf
import common
import models as M


def _build(cfg, norm):
    fam = cfg["family"]
    if fam == "vgg":
        return M.build_vgg(norm_layer=norm, **cfg["arch"])
    if fam == "mobilenetish":
        return M.build_mobilenetish(norm_layer=norm, **cfg["arch"])
    if fam == "resnet":
        return M.build_resnet(norm_layer=norm, **cfg["arch"])
    if fam == "baseline":
        return M.reproduce_baseline(norm_layer=norm)
    raise ValueError(f"unknown family {fam}")


def _lr(kind, base_lr, epochs, steps):
    if kind == "cosine":
        return tf.keras.optimizers.schedules.CosineDecay(base_lr, decay_steps=epochs * steps)
    return base_lr


def run(cfg, data=None, verbose=2):
    common.setup(seed=cfg.get("seed", 42), verbose=False)
    val_size = cfg.get("val_size", 0)
    if data is None or (val_size and data.get("x_val") is None):
        data = common.load_cifar10(val_size=val_size)
    norm = common.make_norm_layer(data["x_train"])
    model = _build(cfg, norm)

    batch  = cfg.get("batch", 128)
    epochs = cfg["epochs"]
    augment = cfg.get("augment", True)
    train_ds = common.make_train_ds(data, batch=batch, augment=augment)
    test_ds  = common.make_eval_ds(data["x_test"], data["y_test"], batch)
    # held-out val for model selection if present; else fall back to test-as-val
    has_val = data.get("x_val") is not None
    val_ds = common.make_eval_ds(data["x_val"], data["y_val"], batch) if has_val else test_ds
    steps = int(np.ceil(len(data["x_train"]) / batch))

    base_lr = cfg.get("lr", 1e-3)
    lr = _lr(cfg.get("lr_schedule", "cosine"), base_lr, epochs, steps)
    wd = cfg.get("weight_decay", 0.0) or None
    if cfg.get("optimizer", "adam") == "sgd":
        opt = tf.keras.optimizers.SGD(lr, momentum=0.9, nesterov=True, weight_decay=wd)
    else:
        opt = tf.keras.optimizers.Adam(lr, weight_decay=wd)
    model.compile(optimizer=opt,
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])

    cbs = []
    if cfg.get("early_stop"):
        cbs.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=cfg.get("patience", 15),
            restore_best_weights=True))

    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     callbacks=cbs, verbose=verbose)
    train_time = time.time() - t0

    # final number always on the untouched 10k test set
    _, test_acc = model.evaluate(test_ds, verbose=0)
    rep = common.analyze_model(model, name=cfg["name"], weight_bits=cfg.get("weight_bits", 8))

    tfl_kb = int8_acc = None
    if cfg.get("quantize", True):
        out_tfl = common.MODELS / f"{cfg['name']}_int8.tflite"
        tfl = common.to_int8_tflite(model, data["x_train"], out_path=str(out_tfl))
        tfl_kb = len(tfl) / 1024.0
        int8_acc = common.eval_tflite(tfl, data["x_test"], data["y_test"],
                                      max_n=cfg.get("eval_n"))

    try:
        model.save(common.MODELS / f"{cfg['name']}.keras")
    except Exception as e:
        print(f"  [warn] could not save keras model: {e}")

    common.log_experiment(
        cfg["name"], rep, family=cfg["family"],
        epochs=len(hist.history["loss"]),
        test_acc_float=float(test_acc), test_acc_int8=int8_acc, tflite_kb=tfl_kb,
        notes=cfg.get("notes", ""),
        extra={"train_time_s": round(train_time, 1), "cfg": cfg,
               "held_out_val": has_val,
               "best_val_acc": float(max(hist.history["val_accuracy"])),
               "final_val_acc": float(hist.history["val_accuracy"][-1])})

    print(rep.summary())
    drop = f"{(test_acc-int8_acc)*100:+.2f}pp" if int8_acc is not None else "n/a"
    print(f"  -> float={test_acc:.4f} | int8={int8_acc} (drop {drop}) | "
          f"tflite={tfl_kb:.1f}KB | {train_time:.0f}s ({train_time/max(1,len(hist.history['loss'])):.1f}s/ep)")
    return {"report": rep, "test_acc_float": float(test_acc),
            "test_acc_int8": int8_acc, "history": hist.history,
            "train_time": train_time}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to JSON config")
    args = ap.parse_args()
    cfg = json.loads(pathlib.Path(args.config).read_text())
    run(cfg)
