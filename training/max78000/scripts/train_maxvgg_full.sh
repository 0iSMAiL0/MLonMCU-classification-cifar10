#!/usr/bin/env bash
# Full MAX78000 QAT training for the project's two models, 8-bit and 4-bit.
# Standard ai8x CIFAR recipe: 300 epochs, late QAT (starts epoch 210), Adam.
# --validation-split 0 => eval is on the 10k test set (best Top1 = test accuracy).
# Order: fast_8bit first (first real number in ~1h), then common_8bit, then 4-bit variants.
cd "${AI8X_TRAINING:-$HOME/ai8x-training}" || exit 1
export PATH="$PWD/.venv/bin:$PATH"

run() {  # model  name  qat_policy
    echo "################ TRAIN $2 (model=$1, qat=$3) $(date +%H:%M) ################"
    python train.py --deterministic --epochs 300 --optimizer Adam --lr 0.001 --wd 0 \
        --compress policies/schedule-cifar-nas.yaml --model "$1" --dataset CIFAR10 \
        --device MAX78000 --batch-size 100 --print-freq 500 --validation-split 0 \
        --use-bias --qat-policy "$3" --name "$2" --confusion
    echo "################ DONE $2 $(date +%H:%M) ################"
}

run maxvgg_fast   maxvgg_fast_8bit   policies/qat_policy_late_cifar.yaml
run maxvgg_common maxvgg_common_8bit policies/qat_policy_late_cifar.yaml
run maxvgg_fast   maxvgg_fast_4bit   policies/qat_policy_late_cifar_4bit.yaml
run maxvgg_common maxvgg_common_4bit policies/qat_policy_late_cifar_4bit.yaml
echo "################ ALL MAX78000 QAT RUNS DONE $(date +%H:%M) ################"
