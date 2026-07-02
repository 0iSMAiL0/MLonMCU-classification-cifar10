/*******************************************************************************
 * maxvgg_*_eval : UART-streamed CIFAR-10 evaluation harness.
 *
 * Pairs with board_eval/run_board_eval.py on the host. The host streams real
 * CIFAR-10 *test* images (encoded exactly as the model was trained/synthesized:
 * 1024 little-endian words 0x00bbggrr); this firmware classifies each on the CNN
 * accelerator and replies with the predicted class + measured inference time.
 * The host then computes the real on-hardware accuracy / latency / per-class /
 * confusion. This is how we get FINAL measured results (not camera-dependent).
 *
 * Protocol (binary, little-endian) -- NO printf inside the loop (it would corrupt
 * the binary stream):
 *   host  -> board : 4096 bytes = one image (1024 words, 0x00bbggrr, HWC 32x32)
 *   board -> host  : 6 bytes = [pred:u8][pad:u8][cnn_time_us:u32]
 *
 * The CNN is the SAME synthesized network as the corresponding maxvgg_* project
 * (cnn.c / weights.h unchanged). Only the I/O harness differs.
 *******************************************************************************/

#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "mxc.h"
#include "mxc_device.h"
#include "mxc_delay.h"
#include "uart.h"
#include "board.h"
#include "led.h"
#include "cnn.h"

volatile uint32_t cnn_time; // Stopwatch (set by the CNN ISR in cnn.c)

/* One image buffer: 1024 words = 4096 bytes, written straight to CNN memory. */
static uint32_t input_0[1024];
static int32_t ml_data[CNN_NUM_OUTPUTS];

static mxc_uart_regs_t *uart;

void fail(void)
{
    LED_On(LED_RED);
    while (1) {}
}

/* Blocking read of exactly n bytes from the console UART. */
static void uart_read_exact(uint8_t *buf, int n)
{
    for (int i = 0; i < n; i++) {
        int c;
        do {
            c = MXC_UART_ReadCharacter(uart); // blocks; returns byte or <0 on error
        } while (c < 0);
        buf[i] = (uint8_t)c;
    }
}

static void uart_write_bytes(const uint8_t *buf, int n)
{
    for (int i = 0; i < n; i++)
        MXC_UART_WriteCharacter(uart, buf[i]);
}

int main(void)
{
    MXC_ICC_Enable(MXC_ICC0);

    MXC_SYS_Clock_Select(MXC_SYS_CLOCK_IPO); // Arm core 100 MHz (CNN runs off PCLK)
    SystemCoreClockUpdate();

    uart = MXC_UART_GET_UART(CONSOLE_UART);

    // Bring up the CNN once (50 MHz, div 1 -- same as the measured baseline).
    cnn_enable(MXC_S_GCR_PCLKDIV_CNNCLKSEL_PCLK, MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV1);
    cnn_init();
    cnn_load_weights();
    cnn_load_bias();
    cnn_configure();

    // Send one human-readable banner, THEN go fully binary. The host opens the
    // port, flushes input, and only then starts streaming -- so this line is
    // harmless (it is discarded by reset_input_buffer()).
    printf("EVAL_READY\n");
    fflush(stdout);

    while (1) {
        // Receive one image (4096 bytes) directly into the CNN input buffer.
        uart_read_exact((uint8_t *)input_0, 4096);

        LED_On(LED_GREEN);
        memcpy32((uint32_t *)0x50400000, input_0, 1024);

        cnn_start();
        while (cnn_time == 0)
            MXC_LP_EnterSleepMode(); // wait for the CNN ISR

        cnn_unload((uint32_t *)ml_data);
        LED_Off(LED_GREEN);

        // argmax over the 10 class scores.
        int best = 0;
        int32_t best_v = ml_data[0];
        for (int i = 1; i < CNN_NUM_OUTPUTS; i++) {
            if (ml_data[i] > best_v) {
                best_v = ml_data[i];
                best = i;
            }
        }

        // Reply: [pred][pad][cnn_time_us : u32 little-endian]
        uint8_t resp[6];
        resp[0] = (uint8_t)best;
        resp[1] = 0;
        resp[2] = (uint8_t)(cnn_time & 0xFF);
        resp[3] = (uint8_t)((cnn_time >> 8) & 0xFF);
        resp[4] = (uint8_t)((cnn_time >> 16) & 0xFF);
        resp[5] = (uint8_t)((cnn_time >> 24) & 0xFF);
        uart_write_bytes(resp, 6);
    }

    return 0;
}
