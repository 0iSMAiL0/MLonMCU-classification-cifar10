"""
check_gpu.py - run this AFTER rebooting into Ubuntu with the RTX 5060 enabled.
Confirms whether TensorFlow can actually compute on the GPU. No training is done
(only a tiny matmul + a single conv forward pass).

The RTX 5060 is Blackwell (compute capability sm_120). It needs a TF build with
CUDA 12.8+/cuDNN 9.x that includes sm_120 kernels. If the forward pass below
errors with a PTX/cuDNN/'no kernel image' message, this TF build predates Blackwell
support and we either upgrade TF (`pip install -U tensorflow[and-cuda]`) or train on CPU.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
import tensorflow as tf

print("TF version:", tf.__version__)
try:
    bi = tf.sysconfig.get_build_info()
    print("Built with CUDA:", bi.get("is_cuda_build"),
          "| CUDA", bi.get("cuda_version"), "| cuDNN", bi.get("cudnn_version"))
except Exception as e:
    print("build info unavailable:", e)

gpus = tf.config.list_physical_devices("GPU")
print("GPUs visible to TF:", [g.name for g in gpus])
if not gpus:
    print("\n>>> No GPU visible. Either the dGPU/driver is not active in Ubuntu, or this\n"
          "    TF build lacks CUDA. Training will use the 16-core CPU (still fine, just slower).")
    raise SystemExit(0)

for g in gpus:
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

print("\nRunning a tiny GPU compute test (matmul + conv forward pass)...")
try:
    with tf.device("/GPU:0"):
        a = tf.random.normal([512, 512]); b = tf.random.normal([512, 512])
        _ = tf.matmul(a, b).numpy()
        x = tf.random.normal([8, 32, 32, 3])
        conv = tf.keras.layers.Conv2D(32, 3, padding="same")
        _ = conv(x).numpy()
    print(">>> SUCCESS: GPU compute works (incl. conv). Ready to train on the RTX 5060.")
except Exception as e:
    print(">>> GPU COMPUTE FAILED:\n   ", repr(e))
    print("   Likely Blackwell/cuDNN mismatch. Try: pip install -U 'tensorflow[and-cuda]'\n"
          "   (or run the campaign on CPU - it will still complete).")
