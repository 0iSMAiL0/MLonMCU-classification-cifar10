#!/usr/bin/env python3
"""
On-board CIFAR-10 evaluation for the Coral Dev Board Micro (Edge TPU), over USB
serial. The board runs `classify_cifar_eval`; this host streams preprocessed
test images and tallies measured accuracy + latency. Mirrors the MAX78000
board_eval harness so the two boards get comparable on-hardware numbers.

Protocol (little-endian, binary after one banner):
  board -> host : "EVAL_READY\r\n" once at boot, then binary.
  host  -> board: 3072 bytes = 32*32*3 int8, HWC RGB row-major.
  board -> host : 6 bytes = [pred:u8][pad:u8][infer_time_us:u32].

Image preprocessing MUST match the model's input quant (read from the tflite):
  std_val = (pixel/255 - mean_c) / std_c           # CIFAR train per-channel
  q       = round(std_val / input_scale + input_zp) clamped int8
This is the SAME convention verified in classify_cifar_file.

USAGE:
  python run_coral_eval.py --model ../models/coral/tflite/F4_coral_mobilenet_int8.tflite \
      --n 10000 [--port /dev/ttyACM0] [--out results_F4.json]
  # --port auto-detects the first /dev/ttyACM* if omitted.
"""
import argparse
import glob
import json
import pathlib
import struct
import sys
import time

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def load_cifar_test():
    """CIFAR-10 test set as uint8 HWC [N,32,32,3] + int labels, via Keras."""
    from tensorflow import keras
    (_, _), (xte, yte) = keras.datasets.cifar10.load_data()
    return xte.astype(np.uint8), yte.flatten().astype(np.int64)


def train_stats():
    from tensorflow import keras
    (xtr, _), (_, _) = keras.datasets.cifar10.load_data()
    xtr = xtr.astype("float32") / 255.0
    return xtr.mean((0, 1, 2)), xtr.std((0, 1, 2))


def model_input_quant(model_path):
    """Read (scale, zero_point) of the tflite input tensor."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(model_path))
    it.allocate_tensors()
    s, z = it.get_input_details()[0]["quantization"]
    return float(s), int(z)


def make_encoder(scale, zp, mean, std):
    """uint8 HWC img -> 3072 int8 bytes the model expects."""
    def enc(img_u8):
        x = img_u8.astype("float32") / 255.0
        x = (x - mean) / std                      # per-channel standardize
        q = np.round(x / scale + zp)
        q = np.clip(q, -128, 127).astype(np.int8)
        return q.tobytes()                        # HWC RGB row-major, 3072 bytes
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="the *_int8.tflite for this run (its input quant is used; "
                         "must be the SAME model flashed as classify_cifar_eval)")
    ap.add_argument("--port", default=None, help="serial port (auto-detect if omitted)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--n", type=int, default=10000, help="num test images (max 10000)")
    ap.add_argument("--balanced", action="store_true",
                    help="stratified n/10 per class instead of first-n")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--no-wait-ready", action="store_true")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args()

    import serial

    port = args.port or (sorted(glob.glob("/dev/ttyACM*")) or [None])[0]
    if not port:
        sys.exit("No serial port found (no /dev/ttyACM*). Is the board flashed + plugged in?")
    print(f"port: {port}   model: {pathlib.Path(args.model).name}")

    scale, zp = model_input_quant(args.model)
    mean, std = train_stats()
    enc = make_encoder(scale, zp, mean, std)
    print(f"input quant: scale={scale:.8f} zp={zp}")

    data, labels = load_cifar_test()
    if args.balanced:
        per = args.n // 10
        idx = np.concatenate([np.where(labels == c)[0][:per] for c in range(10)])
    else:
        idx = np.arange(min(args.n, len(data)))
    truth = labels[idx]

    ser = serial.Serial(port, args.baud, timeout=args.timeout)
    time.sleep(0.2)
    ser.reset_input_buffer()

    # Handshake: the board reprints EVAL_READY ~every 500ms until we send the
    # 1-byte START (0xA5). Wait for the banner, send START, then go binary.
    print("Waiting for EVAL_READY ...")
    t0 = time.time()
    line = b""
    seen = False
    while time.time() - t0 < 15:
        ch = ser.read(1)
        if not ch:
            continue
        line += ch
        if b"EVAL_READY" in line:
            seen = True
            print("  got EVAL_READY")
            break
    if not seen:
        print("  WARNING: no EVAL_READY banner seen — is classify_cifar_eval flashed?")
    ser.reset_input_buffer()
    ser.write(b"\xA5")          # START
    ser.flush()
    # After START the board flushes any queued EVAL_READY text, then emits a
    # 2-byte binary SYNC marker (0x5A 0x5A). Read until we find it; everything
    # after is cleanly-aligned binary replies. (This is what makes the stream
    # robust against trailing banner bytes leaking into the binary phase.)
    print("  syncing (waiting for 0x5A5A marker) ...")
    sync_deadline = time.time() + 5
    window = b""
    while time.time() < sync_deadline:
        b = ser.read(1)
        if not b:
            continue
        window += b
        if window[-2:] == b"\x5A\x5A":
            print("  synced")
            break
    else:
        sys.exit("  ERROR: never saw SYNC marker — board/host protocol mismatch.")

    preds = np.full(len(idx), -1, dtype=np.int64)
    times = np.zeros(len(idx), dtype=np.int64)
    wall0 = time.time()
    for i, j in enumerate(idx):
        ser.write(enc(data[j]))
        resp = ser.read(6)
        if len(resp) != 6:
            print(f"\n  timeout/short read at image {i} (got {len(resp)} bytes); stopping")
            break
        pred, _pad, us = struct.unpack("<BBI", resp)
        if pred > 9:
            print(f"\n  desync at image {i}: pred={pred} (>9). Raw reply={resp!r}. "
                  f"Stream misaligned; stopping.")
            break
        preds[i] = pred
        times[i] = us
        if (i + 1) % 200 == 0 or i + 1 == len(idx):
            acc = (preds[:i + 1] == truth[:i + 1]).mean()
            print(f"  [{i+1}/{len(idx)}] running acc {acc*100:5.2f}%  "
                  f"last={CLASSES[pred]} ({us} us)")
    wall = time.time() - wall0
    ser.close()

    done = preds >= 0
    preds, truth, times = preds[done], truth[done], times[done]
    if len(preds) == 0:
        sys.exit("No responses received.")

    acc = float((preds == truth).mean())
    # drop the first inference (TPU warmup) from steady-state latency stats
    steady = times[1:] if len(times) > 1 else times
    print("\n" + "=" * 60)
    print(f"MODEL: {pathlib.Path(args.model).name}   images: {len(preds)}")
    print(f"ACCURACY: {acc*100:.2f}%  ({(preds==truth).sum()}/{len(preds)})")
    print(f"latency : mean {steady.mean():.0f} us | median {np.median(steady):.0f} us "
          f"| min {steady.min()} us | max {times.max()} us(incl warmup)")
    print(f"throughput: {1e6/steady.mean():.0f} inf/s   wall {wall:.1f}s")
    print("\nper-class accuracy:")
    for c in range(10):
        m = truth == c
        if m.any():
            print(f"  {CLASSES[c]:11s}: {(preds[m]==c).mean()*100:5.1f}%  (n={m.sum()})")

    conf = np.zeros((10, 10), dtype=int)
    for t, p in zip(truth, preds):
        conf[t, p] += 1

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps({
            "model": pathlib.Path(args.model).name,
            "n": int(len(preds)),
            "accuracy": acc,
            "latency_mean_us": float(steady.mean()),
            "latency_median_us": float(np.median(steady)),
            "latency_min_us": int(steady.min()),
            "latency_max_us": int(times.max()),
            "throughput_infps": float(1e6 / steady.mean()),
            "per_class_acc": {CLASSES[c]: float((preds[truth == c] == c).mean())
                              for c in range(10) if (truth == c).any()},
            "confusion": conf.tolist(),
            "input_scale": scale, "input_zp": zp,
        }, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()