#!/bin/sh
# Quick end-to-end validation: 3 epochs, early 8-bit QAT, on the small fast model.
# Confirms data load + model + QAT + eval + checkpoint all work before the long runs.
python train.py --deterministic --epochs 3 --optimizer Adam --lr 0.001 \
    --model maxvgg_fast --dataset CIFAR10 --device MAX78000 --batch-size 100 \
    --use-bias --qat-policy policies/qat_policy_smoke.yaml \
    --validation-split 0 --print-freq 100 --confusion "$@"
