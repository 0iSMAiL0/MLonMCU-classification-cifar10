#!/usr/bin/env bash
# Latency-first student (maxvgg_tiny, ~2.8 MMAC) trained two ways:
#   1) WITH knowledge distillation from maxvgg_common (the 89.7% float teacher)
#   2) WITHOUT KD (ablation, to measure how much KD recovers)
# Waits for the current QAT batch to finish first (avoids CPU contention).
cd "${AI8X_TRAINING:-$HOME/ai8x-training}" || exit 1
export PATH="$PWD/.venv/bin:$PATH"

echo "[kd] waiting for the running QAT batch to finish... $(date)"
while pgrep -f "train.py --deterministic" >/dev/null 2>&1; do sleep 120; done
echo "[kd] CPU free; starting $(date)"

TEACHER=$(ls logs/maxvgg_common_8bit___*/maxvgg_common_8bit_best.pth.tar 2>/dev/null | head -1)
echo "[kd] teacher checkpoint: $TEACHER"

COMMON="--deterministic --epochs 300 --optimizer Adam --lr 0.001 --wd 0 \
  --compress policies/schedule-cifar-nas.yaml --model maxvgg_tiny --dataset CIFAR10 \
  --device MAX78000 --batch-size 100 --validation-split 0 --use-bias \
  --qat-policy policies/qat_policy_late_cifar.yaml --confusion"

echo "################ TRAIN maxvgg_tiny WITH KD $(date) ################"
python train.py $COMMON --name maxvgg_tiny_kd_8bit \
  --kd-teacher maxvgg_common --kd-resume "$TEACHER" \
  --kd-student-wt 0.25 --kd-distill-wt 0.75 --kd-teacher-wt 0.0 --kd-temperature 4

echo "################ TRAIN maxvgg_tiny NO-KD (ablation) $(date) ################"
python train.py $COMMON --name maxvgg_tiny_nokd_8bit

echo "################ tiny KD runs DONE $(date) ################"
