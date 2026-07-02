// CIFAR-10 classification sanity check on the Edge TPU, using a batch of test
// images bundled as a file (cifar_test.bin) on the board filesystem. For each
// image it runs INT8 inference, prints predicted vs. true class + inference
// time, then reports overall accuracy and best/avg/worst latency on the subset.
//
// This proves the model + board + INT8 input convention end-to-end before the
// UART-streaming and live-camera apps.
//
// Input convention (verified on host): the INT8 tflite expects raw pixels as
// int8 = pixel - 128, HWC RGB row-major. cifar_test_data.h is already stored in
// that exact byte layout (and it is the SAME layout the camera produces), so we
// memcpy the baked bytes straight into the int8 input tensor — no float math.
//
// To build and flash from coralmicro root:
//    bash build.sh
//    python3 scripts/flashtool.py -e classify_cifar_file

#include <vector>

#include "libs/base/filesystem.h"
#include "libs/base/led.h"
#include "libs/base/timer.h"
#include "libs/tensorflow/classification.h"
#include "libs/tensorflow/utils.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tpu/edgetpu_op.h"
#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include "examples/classify_cifar_file/cifar_test_labels.h"

namespace coralmicro {
namespace {
// Model + test-image blob bundled into the board filesystem (CMakeLists DATA).
// cifar_test.bin is kNumImages*3072 int8 bytes, already preprocessed to the
// EXACT bytes this model's input expects (see cifar_test_labels.h note).
// To use a different model: change kModelPath + DATA, and regenerate the blob.
constexpr char kModelPath[] = "/models/tiny_vgg_int8_edgetpu.tflite";
constexpr char kDataPath[] = "/examples/classify_cifar_file/cifar_test.bin";

// CIFAR INT8 models are tiny; 1 MB arena is plenty.
constexpr int kTensorArenaSize = 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);

[[noreturn]] void Main() {
  printf("CIFAR-10 baked-batch classify (Edge TPU)\r\n");
  LedSet(Led::kStatus, true);

  std::vector<uint8_t> model;
  if (!LfsReadFile(kModelPath, &model)) {
    printf("ERROR: Failed to load %s\r\n", kModelPath);
    vTaskSuspend(nullptr);
  }

  auto tpu_context = EdgeTpuManager::GetSingleton()->OpenDevice();
  if (!tpu_context) {
    printf("ERROR: Failed to get EdgeTpu context\r\n");
    vTaskSuspend(nullptr);
  }

  tflite::MicroErrorReporter error_reporter;
  tflite::MicroMutableOpResolver<1> resolver;
  resolver.AddCustom(kCustomOp, RegisterCustomOp());

  tflite::MicroInterpreter interpreter(tflite::GetModel(model.data()), resolver,
                                       tensor_arena, kTensorArenaSize,
                                       &error_reporter);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("ERROR: AllocateTensors() failed\r\n");
    vTaskSuspend(nullptr);
  }

  auto* input_tensor = interpreter.input_tensor(0);
  if (input_tensor->bytes != static_cast<size_t>(kImageBytes)) {
    printf("ERROR: input tensor is %u bytes, expected %d\r\n",
           (unsigned)input_tensor->bytes, kImageBytes);
    vTaskSuspend(nullptr);
  }
  auto* in = tflite::GetTensorData<int8_t>(input_tensor);

  // Load the preprocessed test images (kNumImages*3072 int8) from the board fs.
  std::vector<uint8_t> images;
  if (!LfsReadFile(kDataPath, &images)) {
    printf("ERROR: Failed to load %s\r\n", kDataPath);
    vTaskSuspend(nullptr);
  }
  if (images.size() != static_cast<size_t>(kNumImages) * kImageBytes) {
    printf("ERROR: %s is %u bytes, expected %d\r\n", kDataPath,
           (unsigned)images.size(), kNumImages * kImageBytes);
    vTaskSuspend(nullptr);
  }

  // Loop forever, reprinting the full run every few seconds. This means you can
  // connect the serial monitor at any time (and to whatever /dev/ttyACM* the
  // board enumerated as) and always see fresh output — no need to press the
  // board's RESET button (which would re-enumerate USB and drop your session).
  // Run the whole batch once, accumulating accuracy + per-class + confusion +
  // latency, then print a compact report and idle. With ~2000 images we do NOT
  // print a line per image (too much spam); we print only the aggregate report,
  // reprinted every few seconds so you can connect any time (no RESET needed).
  // Latencies are microseconds in uint32_t + %lu (newlib-nano printf ignores
  // %ll — it printed literal "lu").
  int correct = 0;
  uint32_t total_us = 0, best_us = UINT32_MAX, worst_us = 0;
  // confusion[t][p], and per-class totals
  static int confusion[10][10] = {{0}};
  int class_total[10] = {0};

  printf("\r\nRunning %d images ...\r\n", kNumImages);
  for (int n = 0; n < kNumImages; ++n) {
    memcpy(in, &images[n * kImageBytes], kImageBytes);
    uint64_t t0 = TimerMicros();
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("ERROR: Invoke() failed on image %d\r\n", n);
      vTaskSuspend(nullptr);
    }
    uint32_t dt = static_cast<uint32_t>(TimerMicros() - t0);
    total_us += dt;
    if (dt < best_us) best_us = dt;
    if (dt > worst_us) worst_us = dt;

    auto results = tensorflow::GetClassificationResults(&interpreter, 0.0f, 1);
    int pred = results.empty() ? 0 : results[0].id;
    int truth = kLabels[n];
    if (truth >= 0 && truth < 10 && pred >= 0 && pred < 10) {
      confusion[truth][pred]++;
      class_total[truth]++;
      if (pred == truth) correct++;
    }
    if ((n + 1) % 200 == 0) printf("  ...%d/%d\r\n", n + 1, kNumImages);
  }

  // Idle loop: reprint the report every few seconds.
  int pass = 0;
  while (true) {
    printf("\r\n===== REPORT (model=%s, %d images) pass %d =====\r\n",
           kModelPath, kNumImages, pass++);
    printf("accuracy : %d/%d = %.2f%%\r\n", correct, kNumImages,
           100.0 * correct / kNumImages);
    printf("latency  : avg %lu us | best %lu us | worst %lu us\r\n",
           (unsigned long)(total_us / kNumImages),
           (unsigned long)best_us, (unsigned long)worst_us);
    printf("(first inference includes one-time TPU warmup; 'best' is steady-state)\r\n");

    printf("\r\nper-class accuracy:\r\n");
    for (int c = 0; c < 10; ++c) {
      int pc = class_total[c] ? (100 * confusion[c][c] / class_total[c]) : 0;
      printf("  %-11s %3d%%  (%d/%d)\r\n", kClassNames[c], pc,
             confusion[c][c], class_total[c]);
    }

    // Confusion matrix (rows=true, cols=pred), CSV-friendly for plotting.
    printf("\r\nconfusion (rows=true, cols=pred):\r\n");
    for (int t = 0; t < 10; ++t) {
      printf("CONF");
      for (int p = 0; p < 10; ++p) printf(",%d", confusion[t][p]);
      printf("\r\n");
    }

    LedSet(Led::kUser, pass & 1);
    vTaskDelay(pdMS_TO_TICKS(5000));
  }
}
}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
}