#!/usr/bin/env bash
# Flash via the official MSDK 'make flash.openocd' (bundled ADI OpenOCD) + capture serial.
# Run under: sg dialout -c "bash flash_make.sh <model>"
m="${1:-tiny}"
SDK="${MAXIM_PATH:-$HOME/MaximSDK}"
SYN="${AI8X_SYNTHESIS:-$HOME/ai8x-synthesis}"
PROJ="$SYN/synthed_max/maxvgg_$m"
OUT="$SYN/serial_$m.txt"
stty -F /dev/ttyACM0 115200 raw -echo 2>/dev/null || true
: > "$OUT"
timeout 28 cat /dev/ttyACM0 > "$OUT" 2>&1 &
CAT=$!
sleep 1
echo "[flash] make flash.openocd maxvgg_$m ..."
( cd "$PROJ" && make flash.openocd MAXIM_PATH="$SDK" BOARD=FTHR_RevA ) > "$SYN/flash_$m.log" 2>&1
echo "[flash] result:"; grep -aiE "Verified OK|Verify Failed|Programming Finished|Resetting|error|fail|no flash bank" "$SYN/flash_$m.log" | sed 's/\r//g' | tail -6
wait $CAT
echo "==== serial ($m) ===="; sed 's/\r//g' "$OUT" | grep -avE "^$"
