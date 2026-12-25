#!/usr/bin/env bash
# Reset-run the (already-flashed+verified) firmware and capture serial, with target-state check.
SYN="${AI8X_SYNTHESIS:-$HOME/ai8x-synthesis}"
stty -F /dev/ttyACM0 115200 raw -echo 2>/dev/null || true
: > "$SYN/serial_tiny.txt"
timeout 25 cat /dev/ttyACM0 > "$SYN/serial_tiny.txt" 2>&1 &
CAT=$!
sleep 1
( cd "$SYN/openocd" && ./run-openocd-maxdap -c "init; reset run; sleep 2500; targets; exit" ) > "$SYN/ocd_reset.log" 2>&1
echo "=== target state after reset run (running vs HardFault) ==="; grep -aiE "running|halted|HardFault|state" "$SYN/ocd_reset.log" | sed 's/\r//g' | tail -3
wait $CAT
echo "=== serial ==="; sed 's/\r//g' "$SYN/serial_tiny.txt" | grep -avE "^$"
