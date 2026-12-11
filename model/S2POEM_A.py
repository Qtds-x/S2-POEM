from functools import partial
import copy
import torch
import torch.nn as nn
import spconv.pytorch as spconv
import math
from model.spiking_neuron import Multispike
from model.POEM import Poem

class GDConv_SNN(spconv.SparseModule):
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


class SEModule_SNN(nn.Module):
    """
    First version: keep SE as ANN-style gate for stability.
    We do not force NI-LIF inside SE.
    """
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
    

    
class GDBlock_SNN(spconv.SparseModule):
    def __init__(self, in_channels, out_channels, kernel_size, stride, norm_fn, dilations=[1, 2, 3, 4], ad_channels=16):
        super().__init__()
        add_channel = ad_channels
        total_channels = out_channels + add_channel

        self.shortcut = spconv.SparseSequential(
            Multispike(),
            spconv.SubMConv3d(in_channels, out_channels, kernel_size=1, padding=1, bias=False),
            norm_fn(out_channels),
        )
        self.pwconv = spconv.SparseSequential(
            Multispike(),
            spconv.SubMConv3d(in_channels, total_channels, kernel_size=1, padding=1, bias=False),
            norm_fn(total_channels),
        )
        self.gdconv = spconv.SparseSequential(
            Multispike(),
            GDConv_SNN(total_channels, stride, dilations=dilations),
            norm_fn(total_channels),
        )
        self.se = SEModule_SNN(total_channels, reduction=2)
        self.conv3 = spconv.SparseSequential(
            Multispike(),
            spconv.SubMConv3d(total_channels, out_channels, kernel_size=1, padding=1, bias=False),
            norm_fn(out_channels),
        )

    def forward(self, input):
        identity = self.shortcut(input)
        x = self.pwconv(input)
        x = self.gdconv(x)
        x = self.se(x)
        x = self.conv3(x)
        return x.replace_feature(x.features + identity.features)


    
class GDBasicBlock_SNN(nn.Module):
    def __init__(self, embed_channels, norm_fn, indice_key, ad_channels=12, bias=False):
        super().__init__()
        self.block = spconv.SparseSequential(
            GDBlock_SNN(embed_channels, embed_channels, kernel_size=3, stride=1, norm_fn=norm_fn, ad_channels=ad_channels),
        )
        self.voxel_block = spconv.SparseSequential(
            GDBlock_SNN(embed_channels, embed_channels, kernel_size=3, stride=1, norm_fn=norm_fn, ad_channels=ad_channels),
            Multispike(),
            spconv.SubMConv3d(embed_channels, embed_channels, kernel_size=3, padding=1, indice_key=indice_key, bias=bias),
            norm_fn(embed_channels),
        )

    def forward(self, x):
        feat = self.block(x)
        x = x.replace_feature(feat.features + x.features)
        res = x
        feat_v = self.voxel_block(x)
        x = x.replace_feature(feat_v.features + res.features)
        return x


class GDDownBlock_SNN(nn.Module):
    def __init__(self, in_channels, embed_channels, depth, sp_indice_key, sub_indice_key, norm_fn, ad_channels=12):
        super().__init__()
        self.down = spconv.SparseSequential(
            Multispike(),
            spconv.SparseConv3d(in_channels, embed_channels, kernel_size=2, stride=2, indice_key=sp_indice_key, bias=False),
            norm_fn(embed_channels),
        )
        self.blocks = nn.ModuleList([
            GDBasicBlock_SNN(embed_channels, norm_fn, sub_indice_key, ad_channels=ad_channels)
            for _ in range(depth)
        ])

    def forward(self, x):
        x = self.down(x)
        for block in self.blocks:
            x = block(x)
        return x




class UpBlock_SNN(nn.Module):
    def __init__(self, in_channels, skip_channels, embed_channels, depth, sp_indice_key, norm_fn=None, down_ratio=2, sub_indice_key=None):
        super().__init__()
        self.up = spconv.SparseSequential(
            Multispike(),
            spconv.SparseInverseConv3d(in_channels, embed_channels, kernel_size=down_ratio, indice_key=sp_indice_key, bias=False),
            norm_fn(embed_channels),
        )
        self.fuse = nn.Sequential(
            Multispike(),
            nn.Linear(skip_channels + embed_channels, embed_channels),
            norm_fn(embed_channels),
            Multispike(),
            nn.Linear(embed_channels, embed_channels),
            norm_fn(embed_channels),
        )

    def forward(self, x, skip_x):
        x = self.up(x)
        x = x.replace_feature(self.fuse(torch.cat([x.features, skip_x.features], dim=1)) + x.features)
        return x


class S2PoemA(nn.Module):
    """
    Lightweight version of E-3DSNN with GDBlock and SpikeTrack-style NI-LIF.

    Key idea:
      - input [M,8] = [pos4, neg4]
      - convert to "polarity batch" with batch_size=2B and channel=4
      - conv / bn operate on merged batch directly
      - each NILIF layer internally does split -> T=2 interaction -> merge
    """
    def __init__(
        self,
        cfg,
        embed_channels=12,
        enc_channels=[12, 24, 48, 48],
        # embed_channels=12,
        # enc_channels=[16, 32, 64, 64],
        enc_depth=[1, 1, 1, 1],
        ad_configs=[12, 12, 8, 0],
        # ad_configs=[12, 12, 8, 8],
        dec_channels=[12, 24, 48, 48],
        # dec_channels=[16, 32, 64, 64],
    ):
        super().__init__()
        in_channels = cfg.input_channel
        assert in_channels == 8, f"This NI-LIF polarity-batch version expects cfg.input_channel=8, got {in_channels}"
        stem_in_channels = in_channels // 2  # 4 after splitting pos/neg

        num_classes = 1
        self.num_stages = len(enc_channels)
        self.embed_channels = embed_channels
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.stem = Poem(
            raw_in_channels=in_channels,
            embed_channels=embed_channels,
            norm_fn=norm_fn,
        )
        
#         self.stem = spconv.SparseSequential(
#             spconv.SubMConv3d(stem_in_channels, embed_channels, kernel_size=3, padding=1, indice_key="stem", bias=False),
#             norm_fn(embed_channels),

#             GDBlockTwoStep(embed_channels, embed_channels, 3, stride=1, norm_fn=norm_fn, ad_channels=embed_channels),
#             BatchAsTimeStepNILIF(embed_channels, D=4),
#             spconv.SubMConv3d(embed_channels, embed_channels, kernel_size=3, padding=1, indice_key="stem", bias=False),
#             norm_fn(embed_channels),
#             GDBlockTwoStep(embed_channels, embed_channels, 3, stride=1, norm_fn=norm_fn, ad_channels=embed_channels),
#             BatchAsTimeStepNILIF(embed_channels, D=4),
#             spconv.SubMConv3d(embed_channels, embed_channels, kernel_size=3, padding=1, indice_key="stem", bias=False),
#             norm_fn(embed_channels),
#         )
        
        


#         self.stem_fusion = PolarityStemFusion(embed_channels, norm_fn)
       

        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(self.num_stages):
            self.enc.append(
                GDDownBlock_SNN(
                    in_channels=embed_channels if i == 0 else enc_channels[i - 1],
                    embed_channels=enc_channels[i],
                    depth=enc_depth[i],
                    norm_fn=norm_fn,
                    sp_indice_key=f"spconv{i}",
                    sub_indice_key=f"subm{i + 1}",
                    ad_channels=ad_configs[i],
                )
            )
            skip_in = embed_channels if i == 0 else enc_channels[i - 1]
            self.dec.append(
                UpBlock_SNN(
                    in_channels=(enc_channels[-1] if i == self.num_stages - 1 else dec_channels[i + 1]),
                    skip_channels=skip_in,
                    embed_channels=dec_channels[i],
                    depth=1,
                    norm_fn=norm_fn,
                    sp_indice_key=f"spconv{i}",
                    sub_indice_key=f"subm{i}",
                )
            )
            
        self.semantic_linear = nn.Sequential(nn.Linear(dec_channels[0], num_classes), nn.Sigmoid())
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, spconv.SubMConv3d, spconv.SparseConv3d, spconv.SparseInverseConv3d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    
    def forward(self, x):
        x = self.stem(x)

        skips = [x]
        for i in range(self.num_stages):
            x = self.enc[i](x)
            skips.append(x)

        x = skips.pop(-1)
        for i in reversed(range(self.num_stages)):
            skip = skips.pop(-1)
            x = self.dec[i](x, skip)

        output = self.semantic_linear(x.features)
        voxel = x.replace_feature(output)
        return output, voxel

