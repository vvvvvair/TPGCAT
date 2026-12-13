from collections import OrderedDict
from functools import partial

import torch.nn.functional as F
from torch import nn
from torchvision.ops import FrozenBatchNorm2d

from .ops import ConvNormLayer, get_activation

FrozenConv = partial(ConvNormLayer, norm=FrozenBatchNorm2d)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut, act="relu"):
        super().__init__()
        stride1, stride2 = 1, stride
        width = ch_out
        self.branch2a = FrozenConv(ch_in, width, 1, stride1, act=act)
        self.branch2b = FrozenConv(width, width, 3, stride2, act=act)
        self.branch2c = FrozenConv(width, ch_out * self.expansion, 1, 1)
        self.shortcut = shortcut
        if not shortcut:
            if stride == 2:
                self.short = nn.Sequential(
                    OrderedDict(
                        [
                            ("pool", nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                            ("conv", FrozenConv(ch_in, ch_out * self.expansion, 1, 1)),
                        ]
                    )
                )
            else:
                self.short = FrozenConv(ch_in, ch_out * self.expansion, 1, stride)
        self.act = get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)
        if self.shortcut:
            short = x
        else:
            short = self.short(x)
        out = out + short
        out = self.act(out)
        return out


class ResidualStage(nn.Module):
    def __init__(self, block, ch_in, ch_out, count, stage_num, act="relu"):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                block(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,
                    shortcut=i != 0,
                    act=act,
                )
            )
            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out


class ResNet50(nn.Module):
    def __init__(self):
        num_stages, return_idx, act = (4, (1, 2, 3), "relu")
        super().__init__()
        block_nums = [3, 4, 6, 3]
        ch_in = 64
        conv_def = [(3, 32, 3, 2, "conv1_1"), (32, 32, 3, 1, "conv1_2"), (32, 64, 3, 1, "conv1_3")]
        self.conv1 = nn.Sequential(
            OrderedDict(
                [(name, FrozenConv(cin, cout, k, s, act=act)) for cin, cout, k, s, name in conv_def]
            )
        )
        ch_out_list = [64, 128, 256, 512]
        block = Bottleneck
        _out_channels = [block.expansion * v for v in ch_out_list]
        self.res_layers = nn.ModuleList()
        for i in range(num_stages):
            stage_num = i + 2
            self.res_layers.append(
                ResidualStage(block, ch_in, ch_out_list[i], block_nums[i], stage_num, act=act)
            )
            ch_in = _out_channels[i]
        self.return_idx = return_idx
        self.conv1.requires_grad_(False)

    def forward(self, x):
        conv1 = self.conv1(x)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)
        outs = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)
        return outs
