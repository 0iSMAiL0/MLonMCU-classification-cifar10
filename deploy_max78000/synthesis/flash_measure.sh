#!/usr/bin/env bash
# flash_measure.sh <model>
# Capture the FTHR serial console while flashing the model's .hex via DAPLink drag-drop (copy).
# Must be run under the dialout group (sg dialout -c "bash flash_measure.sh <m>") to read ttyACM0.
m="$1"
BASE="${AI8X_SYNTHESIS:-$HOME/ai8x-synthesis}"
HEX="$BASE/synthed_max/maxvgg_$m/build/maxvgg_$m.hex"
OUT="$BASE/serial_$m.txt"
DEV=/dev/ttyACM0
DAP="${DAPLINK:-/media/$USER/DAPLINK}"

stty -F "$DEV" 115200 raw -echo 2>/dev/null || true
: > "$OUT"
timeout 30 cat "$DEV" > "$OUT" 2>&1 &
CATPID=$!
sleep 3
echo "[flash] copying $(basename "$HEX") to DAPLINK..."
cp "$HEX" "$DAP/" 2>/dev/null || echo "[flash] cp returned nonzero (normal: DAPLink remounts during programming)"
sync 2>/dev/null || true
wait $CATPID
echo "==== captured serial ($m) ===="
cat "$OUT"
echo "==== end ===="
