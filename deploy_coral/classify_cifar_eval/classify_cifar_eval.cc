// CIFAR-10 full-test-set evaluation over USB serial (Edge TPU).
//
// Mirrors the MAX78000 board_eval harness so we get the SAME kind of measured
// on-hardware accuracy + latency for the Coral models. The host streams test
// images (already preprocessed to the exact int8 bytes this model expects) and
// the board classifies each on the TPU and replies with prediction + time.
//
// Protocol (host <-> board), little-endian, binary after one text banner:
//   board -> host : prints "EVAL_READY\r\n" ONCE at boot, then goes binary.
//   host  -> board: 3072 bytes = 32*32*3 int8, HWC RGB row-major (model input).
//   board -> host : 6 bytes = [pred:uint8][pad:uint8][infer_time_us:uint32].
// Loops forever; the host just streams as many images as it wants.
//
// Input bytes are produced by run_coral_eval.py using THIS model's input
// (scale, zp): q = round(((pixel/255 - mean_c)/std_c)/scale + zp), clamped int8.
//
// To build and flash from coralmicro root:
//    bash build.sh
//    python3 scripts/flashtool.py -e classify_cifar_eval

#include <cstdint>
#include <cstring>
#include <vector>

#include "libs/base/console_m7.h"
#include "libs/base/filesystem.h"
#include "libs/base/led.h"
#include "libs/base/timer.h"
#include "libs/tensorflow/utils.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tpu/edgetpu_op.h"
#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"

namespace coralmicro {
namespace {
constexpr char kModelPath[] = "/models/F4_coral_mobilenet_int8_edgetpu.tflite";
constexpr int kImageBytes = 32 * 32 * 3;  // 3072
constexpr int kTensorArenaSize = 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);

// Block until exactly `size` bytes are read from the serial console.
// vTaskDelay (not taskYIELD) so the USB/CDC RX task actually gets to run and
// refill the 64-byte console buffer between our reads.
void ReadExact(char* buf, int size) {
  int got = 0;
  while (got < size) {
    int n = ConsoleM7::GetSingleton()->Read(buf + got, size - got);
    if (n > 0) got += n;
    else vTaskDelay(pdMS_TO_TICKS(1));
  }
}

[[noreturn]] void Main() {
  LedSet(Led::kStatus, true);

  std::vector<uint8_t> model;
  if (!LfsReadFile(kModelPath, &model)) {
    printf("ERROR: load %s failed\r\n", kModelPath);
    vTaskSuspend(nullptr);
  }
  auto tpu = EdgeTpuManager::GetSingleton()->OpenDevice();
  if (!tpu) {
    printf("ERROR: no EdgeTpu\r\n");
    vTaskSuspend(nullptr);
  }
  tflite::MicroErrorReporter err;
  tflite::MicroMutableOpResolver<1> resolver;
  resolver.AddCustom(kCustomOp, RegisterCustomOp());
  tflite::MicroInterpreter interpreter(tflite::GetModel(model.data()), resolver,
                                       tensor_arena, kTensorArenaSize, &err);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("ERROR: AllocateTensors failed\r\n");
    vTaskSuspend(nullptr);
  }
  auto* input_tensor = interpreter.input_tensor(0);
  auto* output_tensor = interpreter.output_tensor(0);
  if (input_tensor->bytes != static_cast<size_t>(kImageBytes)) {
    printf("ERROR: input is %u bytes, expected %d\r\n",
           (unsigned)input_tensor->bytes, kImageBytes);
    vTaskSuspend(nullptr);
  }
  auto* in = tflite::GetTensorData<int8_t>(input_tensor);
  const int n_out = output_tensor->dims->data[output_tensor->dims->size - 1];
  const int8_t* out = tflite::GetTensorData<int8_t>(output_tensor);

  // Sync: reprint EVAL_READY (~every 500ms) until the host sends a 1-byte START
  // (0xA5). This removes the one-shot-banner timing race — the host can connect
  // any time, see the banner, then write START to begin. Total silence vs a
  // repeating banner also tells us whether the app actually booted.
  {
    char c = 0;
    while (true) {
      printf("EVAL_READY\r\n");
      bool got = false;
      for (int i = 0; i < 500; ++i) {
        if (ConsoleM7::GetSingleton()->Read(&c, 1) == 1) { got = true; break; }
        vTaskDelay(pdMS_TO_TICKS(1));
      }
      if (got && static_cast<uint8_t>(c) == 0xA5) break;
    }
  }

  // Let any queued EVAL_READY text fully flush out of the TX path, then emit a
  // 2-byte binary SYNC marker (0x5A 0x5A). The host reads until it sees this
  // marker; everything after is cleanly-aligned binary replies.
  vTaskDelay(pdMS_TO_TICKS(200));
  {
    uint8_t sync[2] = {0x5A, 0x5A};
    ConsoleM7::GetSingleton()->Write(reinterpret_cast<char*>(sync), 2);
  }

  while (true) {
    // 1. receive one image (3072 int8 bytes) straight into the input tensor
    ReadExact(reinterpret_cast<char*>(in), kImageBytes);

    // 2. run + time inference
    uint64_t t0 = TimerMicros();
    if (interpreter.Invoke() != kTfLiteOk) {
      // reply with a sentinel so the host doesn't hang
      uint8_t reply[6] = {0xFF, 0, 0, 0, 0, 0};
      ConsoleM7::GetSingleton()->Write(reinterpret_cast<char*>(reply), 6);
      continue;
    }
    uint32_t us = static_cast<uint32_t>(TimerMicros() - t0);

    // 3. argmax over int8 logits
    int pred = 0;
    int8_t best = out[0];
    for (int k = 1; k < n_out; ++k) {
      if (out[k] > best) { best = out[k]; pred = k; }
    }

    // 4. reply: [pred:u8][pad:u8][us:u32 LE]
    uint8_t reply[6];
    reply[0] = static_cast<uint8_t>(pred);
    reply[1] = 0;
    memcpy(&reply[2], &us, 4);  // little-endian on Cortex-M7
    ConsoleM7::GetSingleton()->Write(reinterpret_cast<char*>(reply), 6);

    static uint32_t toggle = 0;
    LedSet(Led::kUser, (++toggle) & 0x20);  // slow blink = alive
  }
}
}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
}