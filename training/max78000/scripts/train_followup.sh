#!/usr/bin/env bash
# Follow-ups driven by tonight's findings:
#  - early-QAT (start 150) clearly helped `fast`; try it on the latency-first `tiny` (no KD).
#  - KD HURT tiny under late-QAT (heavy distill vs quantization). Retry with EARLY QAT + a
#    GENTLE KD (student 0.6 / distill 0.4, temp 3) to see if a lighter teacher signal helps.
cd "${AI8X_TRAINING:-$HOME/ai8x-training}" || exit 1
export PATH="$PWD/.venv/bin:$PATH"

echo "[followup] waiting for overnight queue to finish... $(date)"
while pgrep -f "train_overnight.sh" >/dev/null 2>&1 || pgrep -f "train.py --deterministic" >/dev/null 2>&1; do
    sleep 60
done
echo "[followup] CPU free; starting $(date)"

TEACHER=$(ls logs/maxvgg_common_8bit___*/maxvgg_common_8bit_best.pth.tar 2>/dev/null | head -1)
BASE="--deterministic --epochs 300 --optimizer Adam --lr 0.001 --wd 0 --compress policies/schedule-cifar-nas.yaml --model maxvgg_tiny --dataset CIFAR10 --device MAX78000 --batch-size 100 --validation-split 0 --use-bias --confusion"

echo "######## tiny_noKD_earlyqat $(date) ########"
python train.py $BASE --qat-policy policies/qat_policy_early_cifar.yaml --name maxvgg_tiny_nokd_earlyqat

echo "######## tiny_KDgentle_earlyqat $(date) ########"
python train.py $BASE --qat-policy policies/qat_policy_early_cifar.yaml --name maxvgg_tiny_kdgentle_earlyqat \
    --kd-teacher maxvgg_common --kd-resume "$TEACHER" \
    --kd-student-wt 0.6 --kd-distill-wt 0.4 --kd-teacher-wt 0.0 --kd-temperature 3

echo "######## followup DONE $(date) ########"
