// Live CIFAR-10 classification from the on-board camera (Edge TPU).
//
// Mirrors the MAX78000 maxvgg_*_cam demo: grab a 32x32 RGB frame, run INT8
// inference on the TPU, accumulate logits over BEST_OF_N frames, print the
// top-3 classes. The User LED reflects the top class confidence.
//
// PREPROCESSING (key difference from detect_faces): the standardized CIFAR
// models do NOT take raw camera bytes. We map each raw byte through a baked
// 256x3 lookup table (std_lut.h) that reproduces, per channel:
//     q = round(((pixel/255 - mean_c)/std_c)/scale + zp)   (int8)
// i.e. exactly what the model input expects — one table read per byte, no
// float math on the hot path. (A RAW-trained model could skip the LUT and feed
// camera bytes directly; that's the no-standardization comparison experiment.)
//
// To build and flash from coralmicro root:
//    bash build.sh
//    python3 scripts/flashtool.py -e classify_cifar_cam

#include <cstdint>
#include <vector>

#include "libs/base/led.h"
#include "libs/base/timer.h"
#include "libs/camera/camera.h"
#include "libs/tensorflow/classification.h"
#include "libs/tensorflow/utils.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tpu/edgetpu_op.h"
#include "libs/base/filesystem.h"
#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include "examples/classify_cifar_cam/std_lut.h"

namespace coralmicro {
namespace {
constexpr char kModelPath[] = "/models/F4_coral_mobilenet_int8_edgetpu.tflite";
constexpr int kW = 32, kH = 32, kCh = 3;
constexpr int kImageBytes = kW * kH * kCh;
constexpr int kBestOfN = 5;   // accumulate logits over N frames (like MAX cam)
constexpr int kTensorArenaSize = 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);

const char* const kClasses[10] = {
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"};

[[noreturn]] void Main() {
  printf("CIFAR-10 live camera classify (Edge TPU)\r\n");
  LedSet(Led::kStatus, true);

  std::vector<uint8_t> model;
  if (!LfsReadFile(kModelPath, &model)) {
    printf("ERROR: load %s failed\r\n", kModelPath);
    vTaskSuspend(nullptr);
  }
  auto tpu = EdgeTpuManager::GetSingleton()->OpenDevice();
  if (!tpu) { printf("ERROR: no EdgeTpu\r\n"); vTaskSuspend(nullptr); }

  tflite::MicroErrorReporter err;
  tflite::MicroMutableOpResolver<1> resolver;
  resolver.AddCustom(kCustomOp, RegisterCustomOp());
  tflite::MicroInterpreter interpreter(tflite::GetModel(model.data()), resolver,
                                       tensor_arena, kTensorArenaSize, &err);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("ERROR: AllocateTensors failed\r\n"); vTaskSuspend(nullptr);
  }
  auto* input_tensor = interpreter.input_tensor(0);
  auto* output_tensor = interpreter.output_tensor(0);
  if (input_tensor->bytes != static_cast<size_t>(kImageBytes)) {
    printf("ERROR: input %u bytes != %d\r\n",
           (unsigned)input_tensor->bytes, kImageBytes);
    vTaskSuspend(nullptr);
  }
  auto* in = tflite::GetTensorData<int8_t>(input_tensor);
  const int n_out = output_tensor->dims->data[output_tensor->dims->size - 1];

  // Output dequant (logits) for accumulating across frames.
  float out_scale; int out_zp;
  {
    auto q = output_tensor->params;
    out_scale = q.scale; out_zp = q.zero_point;
  }

  // Camera up, streaming.
  CameraTask::GetSingleton()->SetPower(true);
  CameraTask::GetSingleton()->Enable(CameraMode::kStreaming);

  // Scratch RGB frame buffer (uint8, 32x32x3) — camera writes here, then we
  // map through the LUT into the int8 input tensor.
  static uint8_t rgb[kImageBytes];

  while (true) {
    float acc[10] = {0};
    // Separate timers for the full sensor->result pipeline. Inference is kept
    // isolated (comparable to board_eval / MAX numbers); acquisition and
    // preprocessing are reported too — the preprocessing (LUT standardization)
    // cost is exactly what a RAW-trained model would save (no LUT). All are
    // summed over the best-of-N frames and divided per-frame at print.
    uint32_t acq_us = 0, prep_us = 0, infer_us = 0;

    for (int f = 0; f < kBestOfN; ++f) {
      CameraFrameFormat fmt{CameraFormat::kRgb, CameraFilterMethod::kBilinear,
                            CameraRotation::k0, kW, kH, false, rgb};
      uint64_t ta = TimerMicros();
      if (!CameraTask::GetSingleton()->GetFrame({fmt})) {
        printf("camera frame failed\r\n");
        continue;
      }
      acq_us += static_cast<uint32_t>(TimerMicros() - ta);

      // standardize via LUT: rgb is HWC, channel index = byte % 3
      uint64_t tp = TimerMicros();
      for (int i = 0; i < kImageBytes; ++i)
        in[i] = kStdLut[i % kCh][rgb[i]];
      prep_us += static_cast<uint32_t>(TimerMicros() - tp);

      uint64_t t0 = TimerMicros();
      if (interpreter.Invoke() != kTfLiteOk) { printf("invoke failed\r\n"); continue; }
      infer_us += static_cast<uint32_t>(TimerMicros() - t0);

      const int8_t* o = tflite::GetTensorData<int8_t>(output_tensor);
      for (int k = 0; k < n_out && k < 10; ++k)
        acc[k] += (o[k] - out_zp) * out_scale;   // dequantized logit
    }

    // top-1 + a simple top-3 print
    int order[10]; for (int k = 0; k < 10; ++k) order[k] = k;
    for (int a = 0; a < 10; ++a)
      for (int b = a + 1; b < 10; ++b)
        if (acc[order[b]] > acc[order[a]]) { int t = order[a]; order[a] = order[b]; order[b] = t; }

    uint32_t a = acq_us / kBestOfN, p = prep_us / kBestOfN, inf = infer_us / kBestOfN;
    printf("\r\n--- top3 (best-of-%d) ---\r\n", kBestOfN);
    printf("  time/frame: acquire %lu + preproc %lu + infer %lu = %lu us total\r\n",
           (unsigned long)a, (unsigned long)p, (unsigned long)inf,
           (unsigned long)(a + p + inf));
    for (int r = 0; r < 3; ++r)
      printf("  %-11s  logit=%6.2f\r\n", kClasses[order[r]], acc[order[r]] / kBestOfN);

    LedSet(Led::kUser, order[0] % 2);  // toggle on top class parity (liveness)
    vTaskDelay(pdMS_TO_TICKS(300));
  }
}
}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
}