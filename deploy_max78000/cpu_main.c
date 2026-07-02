/*******************************************************************************
 * maxvgg_*_cpu : CPU-only (CMSIS-NN) inference, for the accelerator-vs-CPU
 * latency comparison.
 *
 * This runs the SAME quantized maxvgg_* network as the accelerator build, but
 * entirely in SOFTWARE on the Cortex-M4 core (Arm CMSIS-NN q7 kernels) -- the
 * CNN hardware accelerator is NOT used. All weights + activation buffers live in
 * system SRAM/flash. We time cnn_run() with the M4 cycle counter (DWT CYCCNT)
 * and report microseconds at 100 MHz, so it can be put next to the accelerator's
 * measured numbers (tiny 673 us, fast 1248 us, common 2630 us @ 50 MHz CNN clk).
 *
 * The baked input is the same cat sample image (CIFAR test #0). The predicted
 * class + measured CPU latency are printed over UART (115200 8N1).
 *******************************************************************************/

#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include "mxc.h"
#include "mxc_device.h"
#include "mxc_delay.h"
#include "tmr.h"
#include "led.h"
#include "cnn.h"

#define N_ITERS 5      // average over a few runs
#define PROF_TMR MXC_TMR0  // free-running stopwatch (same timer the accelerator build used)

static const char *const cifar10_classes[10] = {
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
};

int main(void)
{
    q7_t *output;
    int output_size;

    MXC_ICC_Enable(MXC_ICC0); // instruction cache (fair: same as accelerator build)

    MXC_SYS_Clock_Select(MXC_SYS_CLOCK_IPO); // 100 MHz Arm core
    SystemCoreClockUpdate();

    printf("\n\n*** maxvgg CPU-only (CMSIS-NN) inference ***\n");
    printf("Core clock: %u Hz\n", (unsigned)SystemCoreClock);

    MXC_Delay(SEC(2)); // let the debugger attach

    // Warm-up (fill caches) -- not timed.
    cnn_run(NULL, 0, &output, &output_size);

    // Timed runs. cnn_run() now times EACH layer internally (MXC_TMR0 stopwatch,
    // reliable on this part unlike DWT CYCCNT) into cnn_layer_us[]; the total is
    // their sum. We keep the best (min) total and its per-layer breakdown.
    uint32_t best = 0xFFFFFFFF, sum = 0;
    uint32_t best_layers[CNN_NLAYERS] = {0};
    for (int it = 0; it < N_ITERS; it++) {
        LED_On(LED_GREEN);
        cnn_run(NULL, 0, &output, &output_size);
        LED_Off(LED_GREEN);
        uint32_t us = 0;
        for (int l = 0; l < CNN_NLAYERS; l++)
            us += cnn_layer_us[l];
        sum += us;
        if (us < best) {
            best = us;
            for (int l = 0; l < CNN_NLAYERS; l++)
                best_layers[l] = cnn_layer_us[l];
        }
        printf("  run %d: %lu us\n", it, (unsigned long)us);
    }

    uint32_t avg = sum / N_ITERS;
    printf("\nCPU inference: best %lu us, avg %lu us (over %d runs) @ %u MHz\n",
           (unsigned long)best, (unsigned long)avg, N_ITERS,
           (unsigned)(SystemCoreClock / 1000000));

    printf("Per-layer (best run):\n");
    for (int l = 0; l < CNN_NLAYERS; l++)
        printf("  layer %d: %7lu us  (%2lu%%)\n", l,
               (unsigned long)best_layers[l],
               (unsigned long)(best ? (100ULL * best_layers[l] / best) : 0));

    // argmax over the 10 class scores.
    int bi = 0;
    q7_t bv = output[0];
    for (int i = 1; i < output_size; i++)
        if (output[i] > bv) { bv = output[i]; bi = i; }
    printf("Prediction: %s (class %d)\n", cifar10_classes[bi], bi);

    printf("Scores:");
    for (int i = 0; i < output_size; i++)
        printf(" %d", (int8_t)output[i]);
    printf("\n");

    while (1) {}
    return 0;
}
