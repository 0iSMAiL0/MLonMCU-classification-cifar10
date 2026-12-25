# Results (auto-generated, sorted by INT8 test accuracy)

| name | family | n_params | weight_kb_8bit | total_mmac | test_acc_float | test_acc_int8 | max78000_fit | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F6_coral_big | vgg | 1150673 | 1120.2 | 152.77 | 0.9209 | 0.9203 | False | Coral high-ceiling (C3_big arch, 1.15M); SLOW on CPU - run LAST/optional |
| F4_coral_mobilenet | mobilenetish | 142225 | 135.3 | 0.89 | 0.9067 | 0.9061 | False | Coral teacher: depthwise-separable [64,128,256]x2 trained long (cheap MACs) |
| F2_resnet20 | resnet | 274049 | 264.6 | 40.81 | 0.9073 | 0.9052 | True | MAX-legal ResNet-20-style (pooling downsample + residual Add); 274K/264KB |
| F1_vgg_deep | vgg | 289649 | 281.1 | 38.63 | 0.9055 | 0.9036 | True | MAX-legal: deeper VGG [32,64,128]x2 (run1 leader C2) retrained long with SGD |
| C3_big | vgg | 1150673 | 1120.2 | 152.77 | 0.9005 | 0.902 | False | wide+deep, approaches MAX78000 weight budget |
| F5_KD_vgg_from_coral | distill | 289649 | 281.1 | 38.63 | 0.9029 | 0.9001 | True | KD from F4_coral_mobilenet alpha=0.3 T=4.0 |
| E0_coral_mobilenetish | mobilenetish | 142225 | 135.3 | 0.89 | 0.8856 | 0.8859 | False | Coral-only depthwise-separable net (NOT MAX78000-legal); higher accuracy ceiling + KD teacher |
| C2_deeper | vgg | 289649 | 281.1 | 38.63 | 0.863 | 0.8617 | True | 2 conv layers per stage (deeper) |
| C1_wider | vgg | 374737 | 364.2 | 39.52 | 0.8121 | 0.809 | True | wider stages |
| C6_4stage | vgg | 243185 | 236.1 | 12.68 | 0.808 | 0.8045 | True | 4 stages -> 2x2 maps before GAP |
| B6_sgd | vgg | 95217 | 92.1 | 10.32 | 0.7829 | 0.7828 | True | SGD+momentum+cosine vs Adam |
| B3_no_dropout | vgg | 95217 | 92.1 | 10.32 | 0.7832 | 0.7819 | True | ablate dropout |
| C5_flatten_fail | vgg | 114417 | 110.9 | 10.34 | 0.7789 | 0.7762 | False | flatten head: 4x4x128=2048 inputs => DEMONSTRATES MAX78000 FC violation |
| A0_baseline_orig | baseline | 546001 | 532.3 | 6.13 | 0.7788 | 0.7712 | False | user's original arch (aug removed from graph); Flatten->Dense(128) has 4096 inputs => FAILS MAX78000 FC<=1024 |
| B2_no_aug | vgg | 95217 | 92.1 | 10.32 | 0.771 | 0.7696 | True | ablate data augmentation |
| B7_avgpool | vgg | 95217 | 92.1 | 10.32 | 0.7517 | 0.7536 | True | average pooling vs max pooling |
| C4_flatten_ok | vgg | 67057 | 64.9 | 7.97 | 0.7513 | 0.7485 | True | flatten head: 4x4x64=1024 inputs => exactly MAX78000-legal |
| B4_l2 | vgg | 95217 | 92.1 | 10.32 | 0.7509 | 0.7466 | True | + L2 weight decay 1e-4 |
| B5_l1 | vgg | 95217 | 92.1 | 10.32 | 0.7446 | 0.7422 | True | + L1 sparsity 1e-5 (relates to pruning) |
| A1_vgg_ref | vgg | 95217 | 92.1 | 10.32 | 0.7408 | 0.737 | True | REFERENCE common-model candidate: 3 VGG stages, BN, GAP head, light dropout, augmentation |
| B1_no_bn | vgg | 94545 | 92.3 | 10.32 | 0.7373 | 0.7354 | True | ablate BatchNorm |
