from functools import partial

import torch
import torch.nn as nn
import spconv.pytorch as spconv

from model.POEM import Poem
from model.S2POEM_A import Group1Norm
from model.spiking_neuron import Multispike


class BasicBlock(nn.Module):
    def __init__(
        self,
        embed_channels,
        norm_fn,
        indice_key,
        bias=False,
    ):
        super().__init__()
        self.block = spconv.SparseSequential(
            Multispike(),
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                indice_key=indice_key,
                bias=bias,
            ),
            norm_fn(embed_channels),
        )
        self.voxel_block = spconv.SparseSequential(
            Multispike(),
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                indice_key=indice_key,
                bias=bias,
            ),
            norm_fn(embed_channels),
            Multispike(),
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                indice_key=indice_key,
                bias=bias,
            ),
            norm_fn(embed_channels),
        )

    def forward(self, x):
        feat = self.block(x) + x.features
        res = feat
        x = self.voxel_block(feat)
        x = x.replace_feature(x.features + res.features)
        return x


class DonwBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        embed_channels,
        depth,
        sp_indice_key,
        norm_fn,
        sub_indice_key,
    ):
        super().__init__()
        self.down = spconv.SparseSequential(
            Multispike(),
            spconv.SparseConv3d(
                in_channels,
                embed_channels,
                kernel_size=2,
                stride=2,
                indice_key=sp_indice_key,
                bias=False,
            ),
            norm_fn(embed_channels),
        )
        self.blocks = nn.ModuleList(
            [
                BasicBlock(
                    embed_channels=embed_channels,
                    norm_fn=norm_fn,
                    indice_key=sub_indice_key,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x):
        x = self.down(x)
        for block in self.blocks:
            x = block(x)
        return x


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        embed_channels,
        sp_indice_key,
        norm_fn,
        down_ratio=2,
    ):
        super().__init__()
        self.up = spconv.SparseSequential(
            Multispike(),
            spconv.SparseInverseConv3d(
                in_channels,
                embed_channels,
                kernel_size=down_ratio,
                indice_key=sp_indice_key,
                bias=False,
            ),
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
        fused_features = self.fuse(
            torch.cat([x.features, skip_x.features], dim=1)
        )
        x = x.replace_feature(fused_features + x.features)
        return x


class S2PoemF(nn.Module):
    def __init__(
        self,
        cfg,
        embed_channels=12,
        enc_channels=(12, 24, 48, 48),
        enc_depth=(1, 1, 1, 1),
        dec_channels=(12, 24, 48, 48),
    ):
        super().__init__()
        in_channels = cfg.input_channel
        self.num_stages = len(enc_channels)
        norm = getattr(cfg, "normalization", None) or "batch"
        if norm == "batch":
            norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        elif norm == "group1":
            if getattr(cfg, "batch_size", 1) != 1:
                raise ValueError("Group1Norm requires batch_size=1")
            norm_fn = Group1Norm
        else:
            raise ValueError(
                f"Unknown normalization '{norm}'; choose 'batch' or 'group1'"
            )

        self.stem = Poem(
            raw_in_channels=in_channels,
            embed_channels=embed_channels,
            norm_fn=norm_fn,
        )

        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(self.num_stages):
            self.enc.append(
                DonwBlock(
                    in_channels=(
                        embed_channels if i == 0 else enc_channels[i - 1]
                    ),
                    embed_channels=enc_channels[i],
                    depth=enc_depth[i],
                    norm_fn=norm_fn,
                    sp_indice_key=f"spconv{i}",
                    sub_indice_key=f"subm{i + 1}",
                )
            )
            self.dec.append(
                UpBlock(
                    in_channels=(
                        enc_channels[-1]
                        if i == self.num_stages - 1
                        else dec_channels[i + 1]
                    ),
                    skip_channels=(
                        embed_channels if i == 0 else enc_channels[i - 1]
                    ),
                    embed_channels=dec_channels[i],
                    norm_fn=norm_fn,
                    sp_indice_key=f"spconv{i}",
                )
            )

        self.semantic_linear = nn.Sequential(
            nn.Linear(dec_channels[0], 1),
            nn.Sigmoid(),
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(
            m,
            (
                nn.Linear,
                spconv.SubMConv3d,
                spconv.SparseConv3d,
                spconv.SparseInverseConv3d,
            ),
        ):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.stem(x)
        skips = [x]

        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)

        x = skips.pop()
        for i in reversed(range(self.num_stages)):
            x = self.dec[i](x, skips.pop())

        output = self.semantic_linear(x.features)
        voxel = x.replace_feature(output)
        return output, voxel

