#!/usr/bin/env python3
"""
On-board CIFAR-10 evaluation over UART.

Streams real CIFAR-10 *test* images to a MAX78000FTHR running the matching
`*_eval` firmware, which classifies each on the CNN accelerator and replies with
its predicted class + measured inference time. We then compute the real,
measured-on-hardware accuracy / latency / per-class / confusion for the model.

Protocol (host <-> board), little-endian:
  host -> board : 4096 bytes = 1024 words (0x00bbggrr per pixel, HWC 32x32)
  board -> host : 6 bytes = [pred:uint8][pad:uint8][cnn_time_us:uint32]
  To stop early the host just closes; the board resets between runs via the
  power-cycle / debugger.

Image encoding MUST match training exactly (ai8x.normalize):
    q = round((pixel/255 - 0.5) * 256)  clamped to [-128, 127]      (signed int8)
  stored as unsigned byte for the C side: u = q & 0xFF  (== q ^ 0x80 shift),
  packed little-endian into a 32-bit word as 0x00bbggrr.

Usage:
    python run_board_eval.py --port /dev/ttyACM0 --n 100 --model common_4bit
    python run_board_eval.py --port /dev/ttyACM0 --n 1000 --balanced
"""
import argparse, struct, sys, time, pathlib
import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def load_cifar_test(root):
    """Load the CIFAR-10 test set (10000 imgs) as uint8 HWC [N,32,32,3] + labels.

    root is the extracted "CIFAR-10 python version" folder.
    """
    import pickle
    with open(pathlib.Path(root) / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NHWC uint8
    labels = np.array(d[b"labels"], dtype=np.int64)
    return data, labels


def encode_image(img_u8):
    """uint8 HWC [32,32,3] -> 1024 little-endian words (0x00bbggrr), ai8x-normalized.

    Returns bytes of length 4096.
    """
    # ai8x.normalize: q = round((p/255 - 0.5)*256) clamped [-128,127]
    f = img_u8.astype(np.float32) / 255.0
    q = np.round((f - 0.5) * 256.0)
    q = np.clip(q, -128, 127).astype(np.int8)
    u = q.astype(np.uint8)                       # signed -> raw byte (two's complement)
    r = u[:, :, 0].astype(np.uint32)
    g = u[:, :, 1].astype(np.uint32)
    b = u[:, :, 2].astype(np.uint32)
    words = (b << 16) | (g << 8) | r             # 0x00bbggrr, matches sampledata.h
    return words.astype("<u4").tobytes()


def pick_indices(labels, n, balanced):
    if balanced:
        per = max(1, n // 10)
        idx = []
        rng = np.random.default_rng(0)
        for c in range(10):
            cls_idx = np.where(labels == c)[0]
            idx.extend(rng.choice(cls_idx, per, replace=False).tolist())
        idx = np.array(idx)
        rng.shuffle(idx)
        return idx[:n] if n < len(idx) else idx
    return np.arange(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--n", type=int, default=100, help="number of test images")
    ap.add_argument("--balanced", action="store_true",
                    help="stratified: equal images per class")
    ap.add_argument("--model", default="?", help="label for the report only")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--no-wait-ready", action="store_true",
                    help="skip waiting for the EVAL_READY banner")
    ap.add_argument("--data", default="data/cifar-10-batches-py",
                    help="extracted CIFAR-10 python folder (contains test_batch)")
    ap.add_argument("--out", default=None, help="optional JSON results path")
    args = ap.parse_args()

    try:
        import serial
    except ImportError:
        sys.exit("pyserial not installed: pip install pyserial")

    data, labels = load_cifar_test(args.data)
    idx = pick_indices(labels, args.n, args.balanced)
    print(f"Evaluating {len(idx)} CIFAR-10 test images on model '{args.model}' "
          f"via {args.port}")

    ser = serial.Serial(args.port, args.baud, timeout=args.timeout)
    time.sleep(0.3)
    ser.reset_input_buffer()

    # Sync: the firmware prints "EVAL_READY\n" once at boot, then goes binary.
    # If we can see it (board was just reset), great -- its RX FIFO is empty and
    # we're aligned. If we don't (board already past the banner from a previous
    # run), we proceed anyway after flushing; press the board's reset for a clean
    # start if results look misaligned.
    if not args.no_wait_ready:
        print("Waiting for EVAL_READY (reset the board if it hangs here)...")
        deadline = time.time() + 10
        line = b""
        while time.time() < deadline:
            ch = ser.read(1)
            if ch == b"\n":
                if b"EVAL_READY" in line:
                    print("  board ready.")
                    break
                line = b""
            elif ch:
                line += ch
        else:
            print("  (no EVAL_READY seen; proceeding anyway)")
    ser.reset_input_buffer()

    preds = np.full(len(idx), -1, dtype=np.int64)
    times = np.zeros(len(idx), dtype=np.int64)
    truth = labels[idx]

    t0 = time.time()
    for i, j in enumerate(idx):
        ser.write(encode_image(data[j]))
        ser.flush()
        resp = ser.read(6)
        if len(resp) != 6:
            print(f"\n[!] timeout/short reply at image {i} (got {len(resp)} bytes). "
                  f"Is the *_eval firmware flashed and running?")
            break
        pred, _pad, cnn_us = struct.unpack("<BBI", resp)
        preds[i] = pred
        times[i] = cnn_us
        if (i + 1) % 20 == 0 or i + 1 == len(idx):
            acc = (preds[:i + 1] == truth[:i + 1]).mean()
            print(f"  {i+1:4d}/{len(idx)}  running acc={acc*100:5.1f}%  "
                  f"last={CLASSES[pred]} ({cnn_us} us)")
    wall = time.time() - t0

    done = preds >= 0
    preds, truth, times = preds[done], truth[done], times[done]
    if len(preds) == 0:
        sys.exit("No results collected.")

    acc = (preds == truth).mean()
    print("\n" + "=" * 60)
    print(f"MODEL: {args.model}   images: {len(preds)}")
    print(f"ACCURACY (top-1, measured on board): {acc*100:.2f}%  "
          f"({(preds==truth).sum()}/{len(preds)})")
    print(f"LATENCY/inference: mean {times.mean():.0f} us  "
          f"min {times.min()} us  max {times.max()} us")
    print(f"Throughput: {1e6/times.mean():.1f} inf/s   wall {wall:.1f}s")

    print("\nPer-class accuracy:")
    for c in range(10):
        m = truth == c
        if m.sum():
            print(f"  {CLASSES[c]:11s}: {(preds[m]==c).mean()*100:5.1f}%  "
                  f"(n={m.sum()})")

    print("\nConfusion (rows=true, cols=pred):")
    conf = np.zeros((10, 10), dtype=int)
    for t, p in zip(truth, preds):
        conf[t, p] += 1
    hdr = "        " + " ".join(f"{c[:3]:>4s}" for c in CLASSES)
    print(hdr)
    for c in range(10):
        print(f"  {CLASSES[c][:5]:5s} " + " ".join(f"{conf[c,k]:4d}" for k in range(10)))

    if args.out:
        import json
        pathlib.Path(args.out).write_text(json.dumps({
            "model": args.model, "n": int(len(preds)),
            "accuracy": float(acc),
            "latency_us_mean": float(times.mean()),
            "latency_us_min": int(times.min()),
            "latency_us_max": int(times.max()),
            "classes": CLASSES,
            "per_class_acc": {CLASSES[c]: float((preds[truth==c]==c).mean())
                              for c in range(10) if (truth==c).sum()},
            "confusion": conf.tolist(),  # rows=true, cols=pred (for the plot)
        }, indent=2))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
