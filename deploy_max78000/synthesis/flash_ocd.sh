#!/usr/bin/env bash
# flash_ocd.sh <model> : robust flash via ADI prebuilt OpenOCD + capture serial.
# - strips the GNU build-id note (the only 0x0 segment) so the image is flash-only -> verify is meaningful
# - ADI documented flow: reset halt; mass_erase; program; verify; reset (run)
# Run under: sg dialout -c "bash flash_ocd.sh <m>"
m="$1"
SYN="${AI8X_SYNTHESIS:-$HOME/ai8x-synthesis}"
B="$SYN/synthed_max/maxvgg_$m/build"
arm-none-eabi-objcopy -O ihex -R .note.gnu.build-id "$B/max78000.elf" "$B/maxvgg_${m}_flash.hex" 2>/dev/null
IMG="$B/maxvgg_${m}_flash.hex"
OUT="$SYN/serial_$m.txt"
stty -F /dev/ttyACM0 115200 raw -echo 2>/dev/null || true
: > "$OUT"
timeout 45 cat /dev/ttyACM0 > "$OUT" 2>&1 &   # wide window: mass_erase is slow, print comes after
CAT=$!
sleep 1
echo "[ocd] mass_erase + program + verify maxvgg_$m ..."
( cd "$SYN/openocd" && timeout 120 ./run-openocd-maxdap \
    -c "init; reset halt; max32xxx mass_erase 0; program $IMG verify reset exit" ) > "$SYN/ocd_$m.log" 2>&1
echo "[ocd] result:"; grep -aiE "Verified OK|Verify Failed|Programming Finished|mass.?eras|no flash bank|error" "$SYN/ocd_$m.log" | sed 's/\r//g' | tail -6
wait $CAT
echo "==== serial ($m) ===="; sed 's/\r//g' "$OUT" | grep -avE "^$"
