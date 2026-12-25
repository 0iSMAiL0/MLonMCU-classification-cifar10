###################################################################################################
# MAX78000 VGG-style models for this project, ported from the TensorFlow finalists.
# (PROJECT/final_models/common_vgg.py and fast_vgg.py)
###################################################################################################
"""
Two MAX78000 models, expressed with ai8x layers (QAT-ready):

  maxvgg_common : accuracy model  = TF common_vgg (F1/C2). 3 VGG stages, 2 conv/stage (32,64,128).
  maxvgg_fast   : latency model   = TF fast_vgg (A1).      3 stages, 1 conv/stage (32,64,128).

Only MAX78000-legal ops are used: 3x3 conv (stride 1) + BatchNorm + ReLU (fused), 2x2 max-pool
(fused into the next conv), and a global-average-pool + 1x1-conv classifier (`wide=True` => 32-bit
logits, no activation). The input is normalized by the ai8x CIFAR10 data loader, so there is no
in-model normalization layer here (unlike the TF version).

Head note: the TF models end with [maxpool 8->4, then GAP over 4x4]; here we use a single global
average pool over the 8x8 map. Same conv stack, params and MACs; only the final pooling window
differs (8x8 avg is the idiomatic ai8x global-pool head, and 64 is a power of two -> exact on HW).
"""
from torch import nn

import ai8x


class AI85MaxVGGCommon(nn.Module):
    """Accuracy-optimized common model (~290K params, ~38.6 MMAC)."""
    def __init__(self, num_classes=10, num_channels=3, dimensions=(32, 32),
                 bias=False, **kwargs):
        super().__init__()
        # stage 1 @32x32: two 32-ch convs
        self.conv1 = ai8x.FusedConv2dBNReLU(num_channels, 32, 3, stride=1, padding=1,
                                            bias=bias, **kwargs)
        self.conv2 = ai8x.FusedConv2dBNReLU(32, 32, 3, stride=1, padding=1, bias=bias, **kwargs)
        # stage 2 @16x16 (pool fused into first conv): two 64-ch convs
        self.conv3 = ai8x.FusedMaxPoolConv2dBNReLU(32, 64, 3, pool_size=2, pool_stride=2,
                                                   stride=1, padding=1, bias=bias, **kwargs)
        self.conv4 = ai8x.FusedConv2dBNReLU(64, 64, 3, stride=1, padding=1, bias=bias, **kwargs)
        # stage 3 @8x8 (pool fused): two 128-ch convs
        self.conv5 = ai8x.FusedMaxPoolConv2dBNReLU(64, 128, 3, pool_size=2, pool_stride=2,
                                                   stride=1, padding=1, bias=bias, **kwargs)
        self.conv6 = ai8x.FusedConv2dBNReLU(128, 128, 3, stride=1, padding=1, bias=bias, **kwargs)
        # global average pool (8x8) + 1x1 conv classifier -> logits
        self.classifier = ai8x.FusedAvgPoolConv2d(128, num_classes, 1, pool_size=8, pool_stride=8,
                                                  padding=0, bias=bias, wide=True, **kwargs)

    def forward(self, x):  # pylint: disable=arguments-differ
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.classifier(x)
        return x.view(x.size(0), -1)


class AI85MaxVGGFast(nn.Module):
    """Latency-optimized model (~95K params, ~10.3 MMAC -> ~3-4x faster on MAX78000)."""
    def __init__(self, num_classes=10, num_channels=3, dimensions=(32, 32),
                 bias=False, **kwargs):
        super().__init__()
        self.conv1 = ai8x.FusedConv2dBNReLU(num_channels, 32, 3, stride=1, padding=1,
                                            bias=bias, **kwargs)         # @32x32
        self.conv2 = ai8x.FusedMaxPoolConv2dBNReLU(32, 64, 3, pool_size=2, pool_stride=2,
                                                   stride=1, padding=1, bias=bias, **kwargs)  # @16x16
        self.conv3 = ai8x.FusedMaxPoolConv2dBNReLU(64, 128, 3, pool_size=2, pool_stride=2,
                                                   stride=1, padding=1, bias=bias, **kwargs)  # @8x8
        self.classifier = ai8x.FusedAvgPoolConv2d(128, num_classes, 1, pool_size=8, pool_stride=8,
                                                  padding=0, bias=bias, wide=True, **kwargs)

    def forward(self, x):  # pylint: disable=arguments-differ
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x.view(x.size(0), -1)


class AI85MaxVGGTiny(nn.Module):
    """Latency-FIRST model (~24K params, ~2.8 MMAC -> ~3.7x faster than fast, ~14x vs common).
    Half the channels of maxvgg_fast (16,32,64). Meant to be trained with knowledge
    distillation from maxvgg_common to claw back accuracy lost to its small capacity."""
    def __init__(self, num_classes=10, num_channels=3, dimensions=(32, 32),
                 bias=False, **kwargs):
        super().__init__()
        self.conv1 = ai8x.FusedConv2dBNReLU(num_channels, 16, 3, stride=1, padding=1,
                                            bias=bias, **kwargs)         # @32x32
        self.conv2 = ai8x.FusedMaxPoolConv2dBNReLU(16, 32, 3, pool_size=2, pool_stride=2,
                                                   stride=1, padding=1, bias=bias, **kwargs)  # @16x16
        self.conv3 = ai8x.FusedMaxPoolConv2dBNReLU(32, 64, 3, pool_size=2, pool_stride=2,
                                                   stride=1, padding=1, bias=bias, **kwargs)  # @8x8
        self.classifier = ai8x.FusedAvgPoolConv2d(64, num_classes, 1, pool_size=8, pool_stride=8,
                                                  padding=0, bias=bias, wide=True, **kwargs)

    def forward(self, x):  # pylint: disable=arguments-differ
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x.view(x.size(0), -1)


def maxvgg_common(pretrained=False, **kwargs):
    """Constructs the accuracy-optimized common model."""
    assert not pretrained
    return AI85MaxVGGCommon(**kwargs)


def maxvgg_fast(pretrained=False, **kwargs):
    """Constructs the latency-optimized model."""
    assert not pretrained
    return AI85MaxVGGFast(**kwargs)


def maxvgg_tiny(pretrained=False, **kwargs):
    """Constructs the latency-first model (for knowledge distillation)."""
    assert not pretrained
    return AI85MaxVGGTiny(**kwargs)


models = [
    {'name': 'maxvgg_common', 'min_input': 1, 'dim': 2},
    {'name': 'maxvgg_fast', 'min_input': 1, 'dim': 2},
    {'name': 'maxvgg_tiny', 'min_input': 1, 'dim': 2},
]
