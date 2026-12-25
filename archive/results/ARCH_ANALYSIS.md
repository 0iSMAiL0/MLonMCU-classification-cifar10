# Architecture analysis (training-free)

MAX78000 budget: weights <= 432 KB @8-bit (864 KB @4-bit), activations <= 512 KB, FC inputs <= 1024, conv 3x3/1x1 only, ReLU only.

| name | phase | params | weight_KB_8b | weight_KB_4b | MMAC | peak_act_KB | FC_in | MAX78000_fit | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0_baseline_orig | A | 546,001 | 532.3 | 266.2 | 6.1 | 64.0 | 4096 | FAIL | user's original arch (aug removed from graph); Flatten->Dense(128) has |
| A1_vgg_ref | A | 95,217 | 92.1 | 46.1 | 10.3 | 64.0 | 128 | PASS | REFERENCE common-model candidate: 3 VGG stages, BN, GAP head, light dr |
| B1_no_bn | B | 94,545 | 92.3 | 46.2 | 10.3 | 64.0 | 128 | PASS | ablate BatchNorm |
| B2_no_aug | B | 95,217 | 92.1 | 46.1 | 10.3 | 64.0 | 128 | PASS | ablate data augmentation |
| B3_no_dropout | B | 95,217 | 92.1 | 46.1 | 10.3 | 64.0 | 128 | PASS | ablate dropout |
| B4_l2 | B | 95,217 | 92.1 | 46.1 | 10.3 | 64.0 | 128 | PASS | + L2 weight decay 1e-4 |
| B5_l1 | B | 95,217 | 92.1 | 46.1 | 10.3 | 64.0 | 128 | PASS | + L1 sparsity 1e-5 (relates to pruning) |
| B6_sgd | B | 95,217 | 92.1 | 46.1 | 10.3 | 64.0 | 128 | PASS | SGD+momentum+cosine vs Adam |
| B7_avgpool | B | 95,217 | 92.1 | 46.1 | 10.3 | 64.0 | 128 | PASS | average pooling vs max pooling |
| C1_wider | C | 374,737 | 364.2 | 182.1 | 39.5 | 128.0 | 256 | PASS | wider stages |
| C2_deeper | C | 289,649 | 281.1 | 140.6 | 38.6 | 64.0 | 128 | PASS | 2 conv layers per stage (deeper) |
| C3_big | C | 1,150,673 | 1120.2 | 560.1 | 152.8 | 128.0 | 256 | FAIL | wide+deep, approaches MAX78000 weight budget |
| C4_flatten_ok | C | 67,057 | 64.9 | 32.4 | 8.0 | 64.0 | 1024 | PASS | flatten head: 4x4x64=1024 inputs => exactly MAX78000-legal |
| C5_flatten_fail | C | 114,417 | 110.9 | 55.4 | 10.3 | 64.0 | 2048 | FAIL | flatten head: 4x4x128=2048 inputs => DEMONSTRATES MAX78000 FC violatio |
| C6_4stage | C | 243,185 | 236.1 | 118.1 | 12.7 | 64.0 | 128 | PASS | 4 stages -> 2x2 maps before GAP |
| E0_coral_mobilenetish | E | 142,225 | 135.3 | 67.6 | 0.9 | 128.0 | 256 | FAIL | Coral-only depthwise-separable net (NOT MAX78000-legal); higher accura |
