#!/usr/bin/env bash
# Run 2 ("finalists"): long SGD+cosine+weight-decay training, 45k/5k/10k split.
# Ordered MAX-first so the priority results land even if the run is cut short.
# Not `set -e`: a failure in one stage must not skip the rest.
cd /home/ismail/MA2/MLonMCU/PROJECT || exit 1
source .venv/bin/activate

echo "############ [run2] STAGE 1: MAX-legal finalists + Coral teacher ############"
python experiments/run_batch.py --names F1_vgg_deep,F2_resnet20,F4_coral_mobilenet

echo "############ [run2] STAGE 2: knowledge distillation (Coral teacher -> VGG student) ############"
python experiments/distill.py \
    --teacher results/models/F4_coral_mobilenet.keras \
    --student F1_vgg_deep --name F5_KD_vgg_from_coral \
    --epochs 200 --alpha 0.3 --T 4 --optimizer sgd --lr 0.1

echo "############ [run2] STAGE 3 (optional, slow): high-ceiling Coral model ############"
python experiments/run_batch.py --names F6_coral_big

echo "############ [run2] DONE ############"
