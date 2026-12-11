import torch
import numpy as np
from torch.autograd import Function
from lib.hais_ops import HAIS_OP
import spconv.pytorch as spconv

class Voxelization_Idx(Function):
    @staticmethod
    def forward(ctx, coords, batchsize, mode=4):
        assert coords.is_contiguous()
        N = coords.size(0)
        output_coords = coords.new()

        input_map = torch.IntTensor(N).zero_()
        output_map = input_map.new()

        HAIS_OP.voxelize_idx(coords, output_coords, input_map, output_map, batchsize, mode)
        return output_coords, input_map, output_map

    @staticmethod
    def backward(ctx, a=None, b=None, c=None):
        return None

voxelization_idx = Voxelization_Idx.apply


class Voxelization(Function):
    @staticmethod
    def forward(ctx, feats, map_rule, mode=4):
        assert map_rule.is_contiguous()
        assert feats.is_contiguous()
        N, C = feats.size()
        M = map_rule.size(0)
        maxActive = map_rule.size(1) - 1

        output_feats = torch.cuda.FloatTensor(M, C).zero_()
        ctx.for_backwards = (map_rule, mode, maxActive, N)

        HAIS_OP.voxelize_fp(feats, output_feats, map_rule, mode, M, maxActive, C)
        return output_feats

    @staticmethod
    def backward(ctx, d_output_feats):
        map_rule, mode, maxActive, N = ctx.for_backwards
        M, C = d_output_feats.size()

        d_feats = torch.cuda.FloatTensor(N, C).zero_()
        HAIS_OP.voxelize_bp(d_output_feats.contiguous(), d_feats, map_rule, mode, M, maxActive, C)
        return d_feats, None, None

voxelization = Voxelization.apply


class BaseDataLoader(torch.utils.data.Dataset):
    def __init__(self, configs):
        self.configs = configs
        self.root = configs.root
        self.whole_t = configs.whole_t
        self.res = configs.res
        self.input_channel = configs.input_channel
        self.spatial_shape = np.asarray(
            getattr(configs, 'spatial_shape', [11 * 32, 9 * 32, 256 * 32]),
            dtype=np.int32,
        )

    def custom_collate(self, batch):
        batch_size = len(batch)
        loc_batches = []
        feature_batches = []
        seg_label_batches = []
        idx_label_batches = []

        for i, ev in enumerate(batch):
            ev_loc = ev['ev_loc']
            loc = np.hstack((i * np.ones((ev_loc.shape[0], 1)), ev_loc))
            loc_batches.append(loc)


            feature = ev['evs_norm'][:, 0:4]
            feature_batches.append(feature)

            seg_label_batches.append(ev['seg_label'])
            idx_label_batches.append(ev['idx'])

        locs_batches = np.concatenate(loc_batches, axis=0)
        seg_label_batches = np.concatenate(seg_label_batches, axis=0)
        idx_label_batches = np.concatenate(idx_label_batches, axis=0)

        locs_batches = torch.from_numpy(locs_batches).to(torch.int64).contiguous()


        voxel_locs, p2v_map, v2p_map = voxelization_idx(locs_batches, batch_size, 4)

        feature_batches = torch.from_numpy(np.concatenate(feature_batches, axis=0)).float().contiguous().cuda()


        if self.input_channel == 8:
            # POEM input: polarity-specific xyz means and log event counts.
            xyz = feature_batches[:, 0:3].contiguous()
            polarity = feature_batches[:, 3:4].contiguous()
            pos_mask = polarity
            neg_mask = 1.0 - polarity
            map_rule = v2p_map.cuda()
            pos_count = voxelization(pos_mask, map_rule, 3)
            neg_count = voxelization(neg_mask, map_rule, 3)
            pos_xyz = voxelization((xyz * pos_mask).contiguous(), map_rule, 3)
            neg_xyz = voxelization((xyz * neg_mask).contiguous(), map_rule, 3)
            voxel_feats = torch.cat(
                [
                    pos_xyz / pos_count.clamp(min=1e-6),
                    torch.log1p(pos_count),
                    neg_xyz / neg_count.clamp(min=1e-6),
                    torch.log1p(neg_count),
                ],
                dim=1,
            )
        elif self.input_channel == 4:
            voxel_feats = voxelization(feature_batches, v2p_map.cuda(), 4)
        elif self.input_channel == 3:
            # Polarity ablation: aggregate normalized x, y and t only.
            voxel_feats = voxelization(feature_batches[:, 0:3].contiguous(), v2p_map.cuda(), 4)
        else:
            raise ValueError('input_channel must be 3, 4 or 8, got {}'.format(self.input_channel))

        max_coord = voxel_locs[:, 1:].max(dim=0).values.cpu().numpy()
        if np.any(max_coord >= self.spatial_shape):
            raise ValueError(
                'Event coordinate {} exceeds spatial_shape {}. Check the dataset config.'.format(
                    max_coord.tolist(), self.spatial_shape.tolist()
                )
            )
        voxel_ev = spconv.SparseConvTensor(
            voxel_feats, voxel_locs.int().cuda(), self.spatial_shape, batch_size
        )

        output = {}
        output['voxel_ev'] = voxel_ev
        output['seg_label'] = torch.from_numpy(seg_label_batches)
        output['p2v_map'] = p2v_map
        output['locs'] = locs_batches
        output['idx_label'] = idx_label_batches

        return output

