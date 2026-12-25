"""
common.py - shared utilities for the CIFAR-10 -> MCU project.

Two deployment targets, two toolchains:
  - MAX78000 (BINDING constraint): Analog Devices ai8x PyTorch toolchain.
      Here we only *model and analyze* (host-side); the real deployment is a
      later ai8x re-implementation + QAT of the SAME architecture.
  - Coral Dev Board Micro: Edge TPU, INT8 TFLite (this TF/Keras flow feeds it directly).

This module provides, for reproducible experiments:
  * setup()              - seeding + GPU/CPU detection (auto-uses a GPU if present)
  * load_cifar10()       - data as float32 in [0,1] (+ raw uint8) and tf.data pipelines
  * make_norm_layer()    - in-model per-channel standardization (folds into 1st conv)
  * analyze_model()      - MAX78000/Coral constraint + cost report (params, KB, MACs)
  * to_int8_tflite()/eval_tflite() - INT8 post-training quantization + accuracy
  * log_experiment()     - append a row to results/results.csv (+ per-run JSON)
  * rebuild_results_table() - regenerate results/RESULTS_TABLE.md from the CSV

All numeric hardware limits are taken from the ai8x-synthesis README (MAX78000).
"""
from __future__ import annotations

import os, json, time, csv, datetime, pathlib
from dataclasses import dataclass, field, asdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")   # quiet TF info logs

import numpy as np
import tensorflow as tf

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT      = pathlib.Path(__file__).resolve().parent.parent
RESULTS   = ROOT / "results"
LOGS      = RESULTS / "logs"
MODELS    = RESULTS / "models"
PLOTS     = RESULTS / "plots"
CSV_PATH  = RESULTS / "results.csv"
for d in (RESULTS, LOGS, MODELS, PLOTS):
    d.mkdir(parents=True, exist_ok=True)

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

# ----------------------------------------------------------------------------
# MAX78000 hardware limits (from ai8x-synthesis README)
# ----------------------------------------------------------------------------
MAX78000 = {
    "weight_mem_bytes_8bit": 432 * 1024,   # 442368 B; x2/x4/x8 at 4/2/1-bit
    "data_mem_bytes":        512 * 1024,   # activation memory
    "max_pixels_per_channel": 8192,        # non-streaming HxW per channel
    "max_layers":            32,
    "max_in_channels":       1024,
    "max_out_channels":      1024,
    "bias_max_out_channels": 512,
    "fc_max_in":             1024,
    "fc_max_out":            1024,
    "allowed_conv_kernels":  {(1, 1), (3, 3)},
    "allowed_activations":   {"relu", "linear", None},  # + Abs (not a keras act)
}


# ----------------------------------------------------------------------------
# Setup / reproducibility / device
# ----------------------------------------------------------------------------
def setup(seed: int = 42, verbose: bool = True) -> dict:
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    info = {"n_gpu": len(gpus), "gpus": [g.name for g in gpus],
            "tf": tf.__version__, "n_cpu": os.cpu_count()}
    if verbose:
        dev = f"GPU x{len(gpus)}" if gpus else f"CPU ({os.cpu_count()} cores)"
        print(f"[setup] TF {tf.__version__} | device: {dev} | seed={seed}")
    return info


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
AUTOTUNE = tf.data.AUTOTUNE


def load_cifar10(val_size=0, seed=42):
    """Return CIFAR-10 as float32 in [0,1] plus raw uint8 and channel mean/std.

    If val_size>0, carve a held-out validation set from the 50k train split
    (used for model selection); the 10k test set then stays completely untouched
    by training/validation and is only used for the final reported number.
    Normalization stats are computed on the (reduced) training portion only -> no leak.
    """
    (xtr, ytr), (xte, yte) = tf.keras.datasets.cifar10.load_data()
    xtr01 = xtr.astype("float32") / 255.0
    xte01 = xte.astype("float32") / 255.0
    ytr = ytr.astype("int32").reshape(-1)
    yte = yte.astype("int32").reshape(-1)

    x_val = y_val = None
    if val_size > 0:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(xtr01))
        v, t = idx[:val_size], idx[val_size:]
        x_val, y_val = xtr01[v], ytr[v]
        xtr01, ytr = xtr01[t], ytr[t]

    mean = xtr01.mean(axis=(0, 1, 2))
    std  = xtr01.std(axis=(0, 1, 2))
    return {
        "x_train": xtr01, "y_train": ytr,
        "x_val": x_val, "y_val": y_val,
        "x_test":  xte01, "y_test":  yte,
        "x_test_raw": xte.astype("uint8"),
        "mean": mean, "std": std,
    }


def _augment(img, label):
    """Standard CIFAR augmentation on [0,1] images: pad-4 + random 32x32 crop + h-flip."""
    img = tf.image.random_flip_left_right(img)
    img = tf.image.resize_with_crop_or_pad(img, 40, 40)
    img = tf.image.random_crop(img, [32, 32, 3])
    return img, label


def make_train_ds(data, batch=128, augment=True):
    tr = tf.data.Dataset.from_tensor_slices((data["x_train"], data["y_train"]))
    tr = tr.shuffle(10000, reshuffle_each_iteration=True)
    if augment:
        tr = tr.map(_augment, num_parallel_calls=AUTOTUNE)
    return tr.batch(batch).prefetch(AUTOTUNE)


def make_eval_ds(x, y, batch=256):
    return tf.data.Dataset.from_tensor_slices((x, y)).batch(batch).prefetch(AUTOTUNE)


def make_datasets(data, batch=128, augment=True):
    """Backward-compatible (train_ds, test_ds)."""
    return (make_train_ds(data, batch, augment),
            make_eval_ds(data["x_test"], data["y_test"], batch))


def make_norm_layer(x_train01):
    """Per-channel standardization layer adapted on [0,1] data.
    Placed as the model's first layer so it folds into conv-1 at int8 time and
    the int8 *input* stays the clean [0,1] range (good for both boards)."""
    norm = tf.keras.layers.Normalization(axis=-1)
    norm.adapt(x_train01)
    return norm


# ----------------------------------------------------------------------------
# Constraint + cost analyzer (MAX78000 focus, Coral notes)
# ----------------------------------------------------------------------------
@dataclass
class ModelReport:
    name: str
    n_params: int = 0
    weight_params: int = 0          # conv+dense weights (the MAX78000 budget)
    weight_kb_8bit: float = 0.0
    weight_kb_4bit: float = 0.0
    total_mmac: float = 0.0         # million multiply-accumulates / inference
    peak_act_kb: float = 0.0        # max (in+out) feature-map bytes at int8
    max_pixels_per_channel: int = 0
    n_layers_counted: int = 0
    fc_max_in: int = 0
    max78000_fit: bool = True
    issues: list = field(default_factory=list)

    def summary(self) -> str:
        ok = "PASS" if self.max78000_fit else "FAIL"
        s = (f"[{self.name}] params={self.n_params:,} | "
             f"weights={self.weight_kb_8bit:.1f}KB@8b ({self.weight_kb_4bit:.1f}KB@4b) | "
             f"{self.total_mmac:.1f} MMAC | peak_act={self.peak_act_kb:.1f}KB | "
             f"MAX78000:{ok} (budget 432KB@8b, 512KB act)")
        if self.issues:
            s += "\n   issues: " + "; ".join(self.issues)
        return s


def _out_hw_c(layer):
    """Return (H, W, C) of a layer's output, or None."""
    try:
        shp = layer.output.shape
    except Exception:
        return None
    dims = [d for d in shp]
    if len(dims) == 4:   # (N,H,W,C)
        return int(dims[1]), int(dims[2]), int(dims[3])
    if len(dims) == 2:   # (N,C)
        return 1, 1, int(dims[1])
    return None


def analyze_model(model, name="model", weight_bits=8) -> ModelReport:
    """Walk a Keras model and produce a MAX78000/Coral constraint + cost report."""
    r = ModelReport(name=name)
    r.n_params = int(model.count_params())
    prev_act_bytes = 0

    for L in model.layers:
        cls = L.__class__.__name__
        ohwc = _out_hw_c(L)
        out_bytes = (ohwc[0] * ohwc[1] * ohwc[2]) if ohwc else 0

        if cls == "Conv2D":
            r.n_layers_counted += 1
            k = tuple(L.kernel_size)
            cin = int(L.input.shape[-1]); cout = int(L.filters)
            if k not in MAX78000["allowed_conv_kernels"]:
                r.issues.append(f"{L.name}: kernel {k} not in {{1x1,3x3}} (MAX78000)")
            if tuple(L.strides) != (1, 1):
                r.issues.append(f"{L.name}: stride {tuple(L.strides)}!=1 (MAX78000: use pooling)")
            wp = k[0] * k[1] * cin * cout
            r.weight_params += wp + (cout if L.use_bias else 0)
            if ohwc:
                r.total_mmac += k[0] * k[1] * cin * cout * ohwc[0] * ohwc[1] / 1e6
                r.max_pixels_per_channel = max(r.max_pixels_per_channel, ohwc[0]*ohwc[1])
            if cin > MAX78000["max_in_channels"] or cout > MAX78000["max_out_channels"]:
                r.issues.append(f"{L.name}: channels {cin}->{cout} exceed 1024")

        elif cls in ("DepthwiseConv2D", "SeparableConv2D"):
            r.n_layers_counted += 1
            r.issues.append(f"{L.name}: {cls} not supported on MAX78000 (Coral-only)")
            r.weight_params += int(sum(np.prod(w.shape) for w in L.get_weights()))

        elif cls == "Dense":
            r.n_layers_counted += 1
            cin = int(L.input.shape[-1]); cout = int(L.units)
            r.fc_max_in = max(r.fc_max_in, cin)
            if cin > MAX78000["fc_max_in"]:
                r.issues.append(f"{L.name}: FC input {cin}>1024 (MAX78000)")
            if cout > MAX78000["fc_max_out"]:
                r.issues.append(f"{L.name}: FC output {cout}>1024 (MAX78000)")
            r.weight_params += cin * cout + (cout if L.use_bias else 0)
            r.total_mmac += cin * cout / 1e6

        # activation check (skip pure logits Dense which we read as linear)
        act = getattr(L, "activation", None)
        act_name = getattr(act, "__name__", None)
        if act_name not in (None, "relu", "linear", "softmax"):
            r.issues.append(f"{L.name}: activation '{act_name}' not in ReLU/Abs (MAX78000)")

        if out_bytes:
            r.peak_act_kb = max(r.peak_act_kb, (prev_act_bytes + out_bytes) / 1024.0)
            prev_act_bytes = out_bytes

    r.weight_kb_8bit = r.weight_params / 1024.0
    r.weight_kb_4bit = r.weight_params / 2 / 1024.0
    # fit at the requested bit width
    weight_budget = MAX78000["weight_mem_bytes_8bit"] * (8 / weight_bits)
    fit = True
    if r.weight_params * (weight_bits / 8) > weight_budget:
        fit = False; r.issues.append(f"weights {r.weight_params*weight_bits/8/1024:.0f}KB@{weight_bits}b > budget")
    if r.peak_act_kb > MAX78000["data_mem_bytes"] / 1024:
        fit = False; r.issues.append(f"peak activation {r.peak_act_kb:.0f}KB > 512KB")
    if r.max_pixels_per_channel > MAX78000["max_pixels_per_channel"]:
        fit = False; r.issues.append(f"{r.max_pixels_per_channel}px/channel > 8192")
    if r.n_layers_counted > MAX78000["max_layers"]:
        fit = False; r.issues.append(f"{r.n_layers_counted} layers > 32")
    # only weight/FC/op issues should fail it; activation/depthwise are hard-fails too
    if any(("not supported" in i) or (">1024" in i) or ("not in {1x1" in i) for i in r.issues):
        fit = False
    r.max78000_fit = fit
    return r


# ----------------------------------------------------------------------------
# INT8 post-training quantization (Coral path) + evaluation
# ----------------------------------------------------------------------------
def to_int8_tflite(model, x_repr01, out_path=None, n_repr=300):
    """Full-integer INT8 PTQ. int8 in/out (Coral/Edge-TPU friendly)."""
    idx = np.random.choice(len(x_repr01), size=min(n_repr, len(x_repr01)), replace=False)
    sample = x_repr01[idx].astype("float32")

    def rep():
        for i in range(len(sample)):
            yield [sample[i:i+1]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    if out_path:
        pathlib.Path(out_path).write_bytes(tfl)
    return tfl


def eval_tflite(tfl_bytes, x01, y, max_n=None):
    """Accuracy of an INT8 TFLite model on (x01 in [0,1], y)."""
    interp = tf.lite.Interpreter(model_content=tfl_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    n = len(x01) if max_n is None else min(max_n, len(x01))
    correct = 0
    for i in range(n):
        x = x01[i:i+1]
        if inp["dtype"] == np.int8:
            x = np.round(x / in_scale + in_zp).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        pred = int(np.argmax(interp.get_tensor(out["index"])[0]))
        correct += (pred == int(y[i]))
    return correct / n


# ----------------------------------------------------------------------------
# Experiment logging
# ----------------------------------------------------------------------------
CSV_FIELDS = ["timestamp", "name", "family", "n_params", "weight_kb_8bit",
              "weight_kb_4bit", "peak_act_kb", "total_mmac", "epochs",
              "test_acc_float", "test_acc_int8", "max78000_fit",
              "tflite_kb", "notes"]


def log_experiment(name, report: ModelReport, *, family="", epochs=0,
                   test_acc_float=None, test_acc_int8=None,
                   tflite_kb=None, notes="", extra=None):
    """Append one row to results/results.csv and dump a per-run JSON."""
    row = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "name": name, "family": family,
        "n_params": report.n_params,
        "weight_kb_8bit": round(report.weight_kb_8bit, 1),
        "weight_kb_4bit": round(report.weight_kb_4bit, 1),
        "peak_act_kb": round(report.peak_act_kb, 1),
        "total_mmac": round(report.total_mmac, 2),
        "epochs": epochs,
        "test_acc_float": None if test_acc_float is None else round(test_acc_float, 4),
        "test_acc_int8":  None if test_acc_int8  is None else round(test_acc_int8, 4),
        "max78000_fit": report.max78000_fit,
        "tflite_kb": None if tflite_kb is None else round(tflite_kb, 1),
        "notes": notes,
    }
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    blob = {**row, "issues": report.issues, "extra": extra or {}}
    (LOGS / f"{name}.json").write_text(json.dumps(blob, indent=2))
    rebuild_results_table()
    return row


def rebuild_results_table():
    """Regenerate results/RESULTS_TABLE.md (sorted by int8 accuracy) from the CSV."""
    if not CSV_PATH.exists():
        return
    with open(CSV_PATH) as f:
        rows = list(csv.DictReader(f))

    def keyf(r):
        v = r.get("test_acc_int8") or r.get("test_acc_float") or "0"
        try: return float(v)
        except Exception: return 0.0
    rows.sort(key=keyf, reverse=True)
    cols = ["name", "family", "n_params", "weight_kb_8bit", "total_mmac",
            "test_acc_float", "test_acc_int8", "max78000_fit", "notes"]
    head = "| " + " | ".join(cols) + " |\n"
    sep  = "| " + " | ".join("---" for _ in cols) + " |\n"
    body = ""
    for r in rows:
        body += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    (RESULTS / "RESULTS_TABLE.md").write_text(
        "# Results (auto-generated, sorted by INT8 test accuracy)\n\n" + head + sep + body)


if __name__ == "__main__":
    setup()
    d = load_cifar10()
    print("CIFAR-10:", d["x_train"].shape, d["x_test"].shape,
          "| channel mean", np.round(d["mean"], 3), "std", np.round(d["std"], 3))
