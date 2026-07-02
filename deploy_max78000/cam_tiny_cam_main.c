/*******************************************************************************
 * maxvgg_tiny_cam : live camera inference for the maxvgg_tiny CIFAR-10 model.
 *
 * Pipeline:  OV7692 (FTHR onboard) --> 32x32 RGB888 frame --> signed-8bit pack
 *            --> CNN data memory (0x50400000) --> maxvgg_tiny --> softmax --> UART.
 *
 * The CNN (cnn.c / weights.h) is the SAME synthesized maxvgg_tiny network that was
 * measured at 673 us. Only the *input source* changed: instead of the baked-in
 * sample image, each frame comes from the camera. The model expects exactly the
 * 3x32x32 layout the synthesizer used: HWC, one 32-bit word per pixel as
 * 0x00bbggrr, each byte shifted from [0,255] to [-128,127] via XOR 0x80.
 *
 * Build/flash from Eclipse (Debug) exactly like the other maxvgg projects.
 * Watch the result on the serial console (115200 8N1, /dev/ttyACM0).
 * Press PB1 (SW1) to capture+classify a frame.
 *
 * @generated-from maxvgg_tiny main.c + MaximSDK CNN/cats-dogs_demo camera path.
 *******************************************************************************/

#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "mxc.h"
#include "mxc_device.h"
#include "mxc_delay.h"
#include "led.h"
#include "pb.h"
#include "board.h"
#include "camera.h"
#include "dma.h"
#include "cnn.h"

/* ------------------------------------------------------------------------- *
 * SELF-TEST switch. Set to 1 to BYPASS the camera and feed the known sample
 * image (a cat) baked into the synthesizer's sampledata.h. If self-test prints
 * "cat ~86.9%", the CNN + load + softmax path is PROVEN correct and any
 * camera-mode misclassification is a camera/preprocessing issue, not a code
 * bug. Set back to 0 for live camera. */
#define SELFTEST 0
#if SELFTEST
#include "sampledata.h"
static const uint32_t sample_input[] = SAMPLE_INPUT_0;
#endif

/* ------------------------------------------------------------------------- *
 * CNN accelerator clock divider switch (latency / power trade-off demo).
 *   The MAX78000 CNN clock source is PCLK = 50 MHz (it CANNOT run at 100 MHz;
 *   the PLL/100 MHz path is MAX78002-only). We can only divide it DOWN.
 *   Set CNN_CLOCK_DIV to 1, 2, or 4:
 *       1 -> 50   MHz  (baseline, fastest)
 *       2 -> 25   MHz  (~2x latency, lower power)
 *       4 -> 12.5 MHz  (~4x latency, lowest power)
 *   Re-build + re-flash after changing it; read the "inference time" printed
 *   below to see the latency scale with the clock.
 * ------------------------------------------------------------------------- */
#define CNN_CLOCK_DIV 1

#if   CNN_CLOCK_DIV == 1
#define CNN_CLOCK_DIVSEL MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV1
#define CNN_CLOCK_MHZ     50
#elif CNN_CLOCK_DIV == 2
#define CNN_CLOCK_DIVSEL MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV2
#define CNN_CLOCK_MHZ     25
#elif CNN_CLOCK_DIV == 4
#define CNN_CLOCK_DIVSEL MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV4
#define CNN_CLOCK_MHZ     12
#else
#error "CNN_CLOCK_DIV must be 1, 2 or 4"
#endif

/* ------------------------------------------------------------------------- *
 * Best-of-N capture. Each PB1 press captures N frames, runs inference on each,
 * and aggregates the raw class scores (logits) across all N before picking the
 * winner. This smooths out per-frame framing/exposure jitter -> a steadier,
 * more confident prediction than a single shot. Set N to 1 to disable.
 * ------------------------------------------------------------------------- */
#define BEST_OF_N 5

/* Camera capture resolution == model input resolution (no rescale needed). */
#define IMAGE_XRES 32
#define IMAGE_YRES 32
#define CAMERA_FREQ (5 * 1000 * 1000)

volatile uint32_t cnn_time; // Stopwatch (set by the CNN ISR in cnn.c)

/* 3x32x32 HWC input, one 0x00bbggrr word per pixel == 1024 words == 4 KB. */
static uint32_t input_0[IMAGE_XRES * IMAGE_YRES];

static const char *const cifar10_classes[CNN_NUM_OUTPUTS] = {
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
};

/* Classification layer buffers. */
static int32_t ml_data[CNN_NUM_OUTPUTS];
static q15_t ml_softmax[CNN_NUM_OUTPUTS];

void fail(void)
{
    printf("\n*** FAIL ***\n\n");
    LED_On(LED_RED);
    while (1) {}
}

/* Load the assembled 32x32 frame into CNN data memory (same as the original
 * load_input(): memory-mapped, NOT the streaming FIFO -- maxvgg_tiny was
 * synthesized without --fifo). 1024 words = the full 3-channel HWC image. */
static void load_input(void)
{
    memcpy32((uint32_t *)0x50400000, input_0, IMAGE_XRES * IMAGE_YRES);
}

/* Print the CNN input buffer as ASCII art over serial, so you can SEE exactly
 * what the model is being fed. input_0[] holds signed pixels (0x00bbggrr ^ 0x80
 * per byte); we undo the ^0x80 to recover [0,255] and map luminance -> chars.
 * If this picture looks like your scene, the camera/capture/format are fine and
 * any misclassification is a model/domain issue -- not a pipeline bug. */
static void preview_ascii(void)
{
    static const char ramp[] = " .:-=+*#%@"; // 10 brightness levels, dark->light
    for (int y = 0; y < IMAGE_YRES; y++) {
        for (int x = 0; x < IMAGE_XRES; x++) {
            uint32_t p = input_0[y * IMAGE_XRES + x] ^ 0x00808080; // back to [0,255]
            uint32_t r = p & 0xFF, g = (p >> 8) & 0xFF, b = (p >> 16) & 0xFF;
            uint32_t lum = (3 * r + 4 * g + b) >> 3; // cheap luminance
            putchar(ramp[(lum * 9) / 255]);
        }
        putchar('\n');
    }
}

/* Grab one 32x32 RGB frame from the camera and pack it into input_0[] in the
 * exact format the synthesized network expects. */
static void capture_camera_frame(void)
{
    uint8_t *raw;
    uint32_t imgLen, w, h;
    uint32_t cnt = 0;

    camera_start_capture_image();

    // Wait for the frame, then fetch the raw RGB888 buffer.
    while (!camera_is_image_rcv()) {}
    camera_get_image(&raw, &imgLen, &w, &h);

    // Diagnostic: confirm the camera actually delivered a 32x32 frame.
    // The OV7692 driver stores RGB888 as 4 BYTES PER PIXEL (one 32-bit word
    // 0x00bbggrr, MSB = padding) -> imgLen = 32*32*4 = 4096. So we stride by 4
    // and read r,g,b from the low 3 bytes, skipping byte k+3. (This matches the
    // working SDK cats-dogs_demo, which loops `k += 4` over raw RGB888.)
    // NOTE: this printf is GUARDED OFF by default — a UART printf at 115200 baud
    // costs ms and is INSIDE the acquisition-timed region, so it would corrupt
    // the measured camera-acquisition latency. Enable only for format debugging.
#if CAMERA_DEBUG_PRINT
    printf("camera: w=%lu h=%lu imgLen=%lu (expect 32/32/4096)\n",
           (unsigned long)w, (unsigned long)h, (unsigned long)imgLen);
#endif

    // Pack -> 0x00bbggrr, shift [0,255] -> [-128,127] with XOR 0x80 per channel.
    for (uint32_t k = 0; k + 3 < imgLen && cnt < IMAGE_XRES * IMAGE_YRES; k += 4) {
        uint8_t r = raw[k];
        uint8_t g = raw[k + 1];
        uint8_t b = raw[k + 2];
        // raw[k + 3] is padding -> skip
        input_0[cnt++] = ((uint32_t)b << 16 | (uint32_t)g << 8 | r) ^ 0x00808080;
    }
}

int main(void)
{
    int i, digs, tens, ret;
    int dma_channel;
    int best_i, best_pct;

    MXC_ICC_Enable(MXC_ICC0); // Enable cache

    // Arm core to 100 MHz (does NOT affect CNN latency; CNN runs off PCLK).
    MXC_SYS_Clock_Select(MXC_SYS_CLOCK_IPO);
    SystemCoreClockUpdate();

#if defined(BOARD_FTHR_REVA)
    // Wait for PMIC 1.8V rail, then power the camera (FTHR-specific).
    MXC_Delay(200000);
    Camera_Power(POWER_ON);
#endif

    printf("\n\n*** maxvgg_tiny live camera (CIFAR-10) ***\n");
    printf("CNN clock: %d MHz (PCLK/%d)\n", CNN_CLOCK_MHZ, CNN_CLOCK_DIV);

    // DO NOT DELETE: lets the debugger interrupt before the CNN starts.
    MXC_Delay(SEC(2));

    // Bring up the CNN with the selected accelerator clock divider.
    cnn_enable(MXC_S_GCR_PCLKDIV_CNNCLKSEL_PCLK, CNN_CLOCK_DIVSEL);
    cnn_init();
    cnn_load_weights();
    cnn_load_bias();
    cnn_configure();

    // Initialize DMA + camera at 32x32 RGB888 (the model's native input size).
    MXC_DMA_Init();
    dma_channel = MXC_DMA_AcquireChannel();

    camera_init(CAMERA_FREQ);
    // USE_DMA (non-streaming): the driver buffers the ENTIRE 32x32 frame and
    // camera_get_image() returns one contiguous buffer (4096 B, 4 bytes/pixel).
    // STREAMING_DMA only keeps a 2-line rolling buffer -> camera_get_image()
    // would return just 2 rows, which is why earlier frames were mostly blank.
    // NOTE: RGB888 must use FIFO_THREE_BYTE (FIFO_FOUR_BYTE is rejected for
    // RGB888 by the driver). The "three byte" FIFO still expands to 4-byte
    // (0x00bbggrr) words in memory, so the capture loop strides by 4.
    ret = camera_setup(IMAGE_XRES, IMAGE_YRES, PIXFORMAT_RGB888, FIFO_THREE_BYTE,
                       USE_DMA, dma_channel);
    if (ret != STATUS_OK) {
        printf("Camera setup failed (err %d)\n", ret);
        fail();
    }

    printf("Ready. Press PB1 (SW1) to capture + classify.\n");

    printf("Best-of-N: N=%d frames per press.\n", BEST_OF_N);

    while (1) {
        // Wait for the button so each capture is deliberate (easier to demo).
        while (!PB_Get(0)) {}
        while (PB_Get(0)) {} // debounce: wait for release
        LED_On(LED_GREEN);

        // Best-of-N: accumulate raw class scores (logits) across N frames, then
        // pick the winner from the sum. Steadier than any single frame.
        int64_t logit_sum[CNN_NUM_OUTPUTS] = { 0 };
        uint32_t total_time = 0;
        uint32_t total_acq = 0; // camera acquisition (capture_camera_frame) us

        for (int frame = 0; frame < BEST_OF_N; frame++) {
#if SELFTEST
            // Bypass the camera: feed the known sample image (a cat).
            memcpy(input_0, sample_input, sizeof(input_0));
            if (frame == 0)
                printf("[SELFTEST] feeding baked sample image (expect cat ~86.9%%)\n");
#else
            // Throw away a few frames so the sensor's auto-exposure/white-balance
            // settles before the frame we actually classify (the first frame
            // after a long idle is usually too dark or saturated).
            for (int warm = 0; warm < 3; warm++) {
                camera_start_capture_image();
                while (!camera_is_image_rcv()) {}
            }
            // Time ONLY the frame we actually classify (one capture+pack), so it
            // is comparable to the Coral GetFrame() acquisition measurement.
            // TMR1, not TMR0 — TMR0 is owned by the CNN accelerator
            // (CNN_INFERENCE_TIMER in cnn.h) for cnn_time; sharing it corrupts both.
            MXC_TMR_SW_Start(MXC_TMR1);
            capture_camera_frame();
            total_acq += MXC_TMR_SW_Stop(MXC_TMR1);
#endif
            if (frame == 0)
                preview_ascii(); // show only the first frame's buffer (diagnostic)
            load_input();

            cnn_start();
            while (cnn_time == 0)
                MXC_LP_EnterSleepMode(); // sleep until the CNN ISR fires
            total_time += cnn_time;

            // Pull this frame's raw logits and add them to the running sum.
            cnn_unload((uint32_t *)ml_data);
            for (i = 0; i < CNN_NUM_OUTPUTS; i++)
                logit_sum[i] += ml_data[i];
        }

        LED_Off(LED_GREEN);

        // Average the accumulated logits, then softmax for a readable % table.
        for (i = 0; i < CNN_NUM_OUTPUTS; i++)
            ml_data[i] = (int32_t)(logit_sum[i] / BEST_OF_N);
        softmax_q17p14_q15((const q31_t *)ml_data, CNN_NUM_OUTPUTS, ml_softmax);

#ifdef CNN_INFERENCE_TIMER
        printf("\nInference time: %u us total over %d frames (%u us/frame, CNN @ %d MHz)\n",
               total_time, BEST_OF_N, total_time / BEST_OF_N, CNN_CLOCK_MHZ);
#if !SELFTEST
        // Camera acquisition (one capture+pack of the classified frame), to
        // compare against Coral's GetFrame() acquisition. Warmup frames are NOT
        // counted (excluded on Coral too).
        printf("Camera acquisition: %u us/frame  ->  pipeline %u us/frame (acq+infer)\n",
               total_acq / BEST_OF_N, (total_acq + total_time) / BEST_OF_N);
#endif
#endif

        // Print the full class table and pick the winner (from the N-frame mean).
        best_i = 0;
        best_pct = -1;
        printf("Classification results (mean of %d frames):\n", BEST_OF_N);
        for (i = 0; i < CNN_NUM_OUTPUTS; i++) {
            digs = (1000 * ml_softmax[i] + 0x4000) >> 15;
            tens = digs % 10;
            digs = digs / 10;
            printf("  Class %d %-11s: %2d.%d%%\n", i, cifar10_classes[i], digs, tens);
            if (digs * 10 + tens > best_pct) {
                best_pct = digs * 10 + tens;
                best_i = i;
            }
        }
        printf(">>> Prediction: %s (%d.%d%%)\n",
               cifar10_classes[best_i], best_pct / 10, best_pct % 10);
    }

    return 0;
}
