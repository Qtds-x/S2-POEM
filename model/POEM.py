"""
Two-step polarity stem and polarity fusion modules for PT-EVSSN.

This file is intended to be placed under your project as:
    model/stem_fusion.py

Typical usage in the main network:

    from model.spiking_neuron import make_polarity_batch
    from model.stem_fusion import build_two_step_stem, PolarityStemFusion

    self.stem = build_two_step_stem(
        stem_in_channels=cfg.input_channel // 2,
        embed_channels=embed_channels,
        norm_fn=norm_fn,
    )
    self.stem_fusion = PolarityStemFusion(embed_channels, norm_fn)

    def forward(self, x):
        x = make_polarity_batch(x)  # [M, 8] -> polarity batch [2M, 4]
        x = self.stem(x)            # still batch=2B
        x = self.stem_fusion(x)     # fused back to batch=B
        ...
"""

from functools import partial
import copy
import torch
import torch.nn as nn
import spconv.pytorch as spconv
import math
from model.spiking_neuron import Multispike, BatchAsTimeStepNILIF, make_polarity_batch, split_batch_to_timesteps


class GDConv_Stem(spconv.SparseModule):
    def __init__(self, out_channels, stride=1, dilations=[1, 2, 3, 4]):
        super().__init__()
        num_splits = len(dilations)
        assert out_channels % num_splits == 0
        temp = out_channels // num_splits
        self.convs = nn.ModuleList([
            spconv.SubMConv3d(temp, temp, kernel_size=3, padding=d, dilation=d, stride=stride)
            for d in dilations
        ])
        self.num_splits = num_splits
        self.temp = temp

    def forward(self, x):
        res = []
        for i in range(self.num_splits):
            features_split = x.features[:, i * self.temp:(i + 1) * self.temp]
            x_split = spconv.SparseConvTensor(features_split, x.indices, x.spatial_shape, x.batch_size)
            # preserve metadata if present
            for attr in ["indice_dict", "grid", "benchmark", "thrust_allocator", "timer"]:
                if hasattr(x, attr):
                    try:
                        setattr(x_split, attr, getattr(x, attr))
                    except Exception:
                        pass
            res.append(self.convs[i](x_split).features)
        x_features = torch.cat(res, dim=1)
        return x.replace_feature(x_features)


class SEModule_Stem(nn.Module):
    def __init__(self, channel, reduction=2):
        super().__init__()
        hidden = max(channel // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            Multispike(),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x_features = x.features
        se = torch.mean(x_features, dim=0)
        se = self.fc(se)
        return x.replace_feature(se * x_features)
    
class GDBlockTwoStep(spconv.SparseModule):
    def __init__(self, in_channels, out_channels, kernel_size, stride, norm_fn, dilations=[1, 2, 3, 4], ad_channels=16):
        super().__init__()
        add_channel = ad_channels
        total_channels = out_channels + add_channel

        self.shortcut = spconv.SparseSequential(
            BatchAsTimeStepNILIF(in_channels, D=4),
            spconv.SubMConv3d(in_channels, out_channels, kernel_size=1, padding=1, bias=False),
            norm_fn(out_channels),
        )
        self.pwconv0 = spconv.SparseSequential(
            BatchAsTimeStepNILIF(in_channels, D=4),
            spconv.SubMConv3d(in_channels, total_channels, kernel_size=1, padding=1, bias=False),
            norm_fn(total_channels),
        )
        self.gdconv = spconv.SparseSequential(
            BatchAsTimeStepNILIF(total_channels, D=4),
            GDConv_Stem(total_channels, stride, dilations=dilations),
            norm_fn(total_channels),
        )
        self.se = SEModule_Stem(total_channels, reduction=2)
        self.pwconv1 = spconv.SparseSequential(
            BatchAsTimeStepNILIF(total_channels, D=4),
            spconv.SubMConv3d(total_channels, out_channels, kernel_size=1, padding=1, bias=False),
            norm_fn(out_channels),
        )

    def forward(self, input):
        identity = self.shortcut(input)
        x = self.pwconv0(input)
        x = self.gdconv(x)
        x = self.se(x)
        x = self.pwconv1(x)
        return x.replace_feature(x.features + identity.features)
    
def build_two_step_stem(
    stem_in_channels,
    embed_channels,
    norm_fn,
    indice_key="stem",
    ad_channels=None,
):
    if ad_channels is None:
        ad_channels = embed_channels

    return spconv.SparseSequential(
            spconv.SubMConv3d(stem_in_channels, embed_channels, kernel_size=3, padding=1, indice_key=indice_key, bias=False),
            norm_fn(embed_channels),
            GDBlockTwoStep(embed_channels, embed_channels, 3, stride=1, norm_fn=norm_fn, ad_channels=ad_channels),
            BatchAsTimeStepNILIF(embed_channels, D=4),
            spconv.SubMConv3d(embed_channels, embed_channels, kernel_size=3, padding=1, indice_key=indice_key, bias=False),
            norm_fn(embed_channels),
            GDBlockTwoStep(embed_channels, embed_channels, 3, stride=1, norm_fn=norm_fn, ad_channels=ad_channels),
            BatchAsTimeStepNILIF(embed_channels, D=4),
            spconv.SubMConv3d(embed_channels, embed_channels, kernel_size=3, padding=1, indice_key=indice_key, bias=False),
            norm_fn(embed_channels),
            # GDBlockTwoStep(embed_channels, embed_channels, 3, stride=1, norm_fn=norm_fn, ad_channels=ad_channels),
            # BatchAsTimeStepNILIF(embed_channels, D=4),
            # spconv.SubMConv3d(embed_channels, embed_channels, kernel_size=3, padding=1, indice_key=indice_key, bias=False),
            # norm_fn(embed_channels),
        )

class PolarityStemFusion(spconv.SparseModule):
    """





    """
    def __init__(self, channels, norm_fn):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(channels * 3, channels, bias=False),
            norm_fn(channels),
            Multispike(),
            nn.Linear(channels, channels, bias=False),
            norm_fn(channels),
        )

    def forward(self, x):
        xs = split_batch_to_timesteps(x)
        x_pos, x_neg = xs[0], xs[1]

        f_pos = x_pos.features
        f_neg = x_neg.features


        f_cat = torch.cat([f_pos, f_neg, f_pos - f_neg], dim=1)
        f = self.fuse(f_cat)


        x = x_pos.replace_feature(f)
        return x
    
    
class Poem(spconv.SparseModule):
    """
    Convenience wrapper: raw [pos4, neg4] input -> polarity batch -> two-step stem -> fusion.

    Use this when you want the whole polarity stem to be a single module.
    If you prefer to keep make_polarity_batch(), stem, and fusion explicit in the main network,
    use build_two_step_stem() + PolarityStemFusion instead.
    """
    def __init__(
        self,
        raw_in_channels,
        embed_channels,
        norm_fn,
        indice_key="stem",
        ad_channels=None,
    ):
        super().__init__()
        assert raw_in_channels % 2 == 0, (
            f"raw_in_channels should be [pos, neg] concatenation, got {raw_in_channels}"
        )
        self.stem = build_two_step_stem(
            stem_in_channels=raw_in_channels // 2,
            embed_channels=embed_channels,
            norm_fn=norm_fn,
            indice_key=indice_key,
            ad_channels=ad_channels,
        )
        self.fusion = PolarityStemFusion(embed_channels, norm_fn)

    def forward(self, x):
        x = make_polarity_batch(x)
        x = self.stem(x)
        x = self.fusion(x)
        return x
