#!/usr/bin/env bash
# Overnight MAX78000 queue. Waits for the running batch (fast_4bit -> common_4bit) to finish,
# then trains the latency-focused models. Each is a single 300-epoch run with late QAT.
cd "${AI8X_TRAINING:-$HOME/ai8x-training}" || exit 1
export PATH="$PWD/.venv/bin:$PATH"

echo "[overnight] waiting for the current batch to finish... $(date)"
while pgrep -f "train_maxvgg_full.sh" >/dev/null 2>&1 || pgrep -f "train.py --deterministic" >/dev/null 2>&1; do
    sleep 120
done
echo "[overnight] CPU free; starting queue $(date)"

TEACHER=$(ls logs/maxvgg_common_8bit___*/maxvgg_common_8bit_best.pth.tar 2>/dev/null | head -1)
echo "[overnight] KD teacher: $TEACHER"

BASE="--deterministic --epochs 300 --optimizer Adam --lr 0.001 --wd 0 --compress policies/schedule-cifar-nas.yaml --dataset CIFAR10 --device MAX78000 --batch-size 100 --validation-split 0 --use-bias --confusion"
KD="--kd-teacher maxvgg_common --kd-resume $TEACHER --kd-student-wt 0.25 --kd-distill-wt 0.75 --kd-teacher-wt 0.0 --kd-temperature 4"

echo "######## 1/4 tiny_KD_8bit (latency model, distilled) $(date) ########"
python train.py $BASE --model maxvgg_tiny --qat-policy policies/qat_policy_late_cifar.yaml --name maxvgg_tiny_kd_8bit $KD

echo "######## 2/4 tiny_noKD_8bit (ablation) $(date) ########"
python train.py $BASE --model maxvgg_tiny --qat-policy policies/qat_policy_late_cifar.yaml --name maxvgg_tiny_nokd_8bit

echo "######## 3/4 tiny_KD_4bit (smallest+fastest deployable) $(date) ########"
python train.py $BASE --model maxvgg_tiny --qat-policy policies/qat_policy_late_cifar_4bit.yaml --name maxvgg_tiny_kd_4bit $KD

echo "######## 4/4 fast_earlyQAT (improved 8-bit recovery for the fast model) $(date) ########"
python train.py $BASE --model maxvgg_fast --qat-policy policies/qat_policy_early_cifar.yaml --name maxvgg_fast_8bit_earlyqat

echo "######## OVERNIGHT QUEUE DONE $(date) ########"
