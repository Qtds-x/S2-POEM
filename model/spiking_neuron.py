import torch
import torch.nn as nn
import spconv.pytorch as spconv



class Quant(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, x, min_value=0.0, max_value=4.0):
        ctx.min = min_value
        ctx.max = max_value
        ctx.save_for_backward(x)
        return torch.round(torch.clamp(x, min=min_value, max=max_value))

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        (x,) = ctx.saved_tensors
        grad_input[x < ctx.min] = 0
        grad_input[x > ctx.max] = 0
        return grad_input, None, None

class Multispike(nn.Module):
    """
        y = round(clamp(x, 0, lens)) / T
    """
    def __init__(self, lens=4, T=None):
        super().__init__()
        self.lens = lens
        self.T = lens if T is None else T

    def forward(self, inputs):
        if isinstance(inputs, spconv.SparseConvTensor):
            feat = Quant.apply(inputs.features, 0.0, float(self.lens)) / float(self.T)
            return inputs.replace_feature(feat)

        return Quant.apply(inputs, 0.0, float(self.lens)) / float(self.T)


class V_AdaNILIF(spconv.SparseModule):
    """
    voxel-level gated adaptive decay
    """
    def __init__(self, channels, D=4):
        super().__init__()
        self.D = D
        self.decay_gate = nn.Sequential(
            nn.Linear(channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, xs):
        assert isinstance(xs, (list, tuple)) and len(xs) == 2
        mem = None
        outs = []

        for x in xs:
            feat = x.features  # [N, C]
            if mem is None:
                u = feat
            else:
                alpha = self.decay_gate(feat)  # [N, 1], voxel-level scalar decay
                u = feat + alpha * mem         # [N, C], broadcast over channels

            q = Quant.apply(u, 0.0, float(self.D))
            s = q / self.D
            mem = u - s
            #mem = u - q
            outs.append(x.replace_feature(s))

        return outs

class VC_AdaNILIF(spconv.SparseModule):
    """
    voxel-channel-level gated adaptive decay
    """
    def __init__(self, channels, D=4):
        super().__init__()
        self.D = D
        self.decay_gate = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, xs):
        assert isinstance(xs, (list, tuple)) and len(xs) == 2
        mem = None
        outs = []

        for x in xs:
            feat = x.features  # [N, C]
            if mem is None:
                u = feat
            else:
                alpha = self.decay_gate(feat)  # [N, C], voxel-channel-level decay
                u = feat + alpha * mem         # [N, C]

            q = Quant.apply(u, 0.0, float(self.D))
            s = q / self.D
            mem = u - s
            #mem = u - q
            outs.append(x.replace_feature(s))

        return outs
    
class learnableNILIF(spconv.SparseModule):
    def __init__(self, channels, D=4):
        super().__init__()
        self.D = D
        self.decay = nn.Parameter(torch.zeros(channels))  # sigmoid -> 0.5 init

    def forward(self, xs):
        assert isinstance(xs, (list, tuple)) and len(xs) == 2
        alpha = torch.sigmoid(self.decay).view(1, -1)
        mem = None
        outs = []

        for x in xs:
            feat = x.features
            if mem is None:
                u = feat
            else:
                u = feat + alpha * mem

            q = Quant.apply(u, 0.0, float(self.D))
            s = q / self.D
            mem = u - s
            outs.append(x.replace_feature(s))

        return outs 
    
class FixedDecayNILIF(spconv.SparseModule):
    """
    non-learnable NILIF with fixed decay.


    1. fixed_decay = 0.5
       alpha shape: [1, 1]

    2. fixed_decay = torch.ones(channels) * 0.5
       alpha shape: [1, C]


    """
    def __init__(self, channels, D=4, fixed_decay=0.5):
        super().__init__()
        self.D = D
        self.channels = channels

        if isinstance(fixed_decay, (float, int)):
            decay = torch.tensor([[float(fixed_decay)]], dtype=torch.float32)  # [1, 1]
        else:
            decay = torch.as_tensor(fixed_decay, dtype=torch.float32)

            if decay.numel() == 1:
                decay = decay.view(1, 1)  # [1, 1]
            else:
                assert decay.numel() == channels, \
                    f"fixed_decay has {decay.numel()} elements, but channels={channels}"
                decay = decay.view(1, channels)  # [1, C]

        self.register_buffer("decay", decay)

    def forward(self, xs):
        assert isinstance(xs, (list, tuple)) and len(xs) == 2

        mem = None
        outs = []

        for x in xs:
            feat = x.features  # [N, C]
            N, C = feat.shape
            assert C == self.channels

            if mem is None:
                u = feat
            else:
                alpha = self.decay.to(device=feat.device, dtype=feat.dtype)
                u = feat + alpha * mem  # [1,1] or [1,C] broadcast to [N,C]

            q = Quant.apply(u, 0.0, float(self.D))
            s = q / self.D
            mem = u - s
            outs.append(x.replace_feature(s))

        return outs
    
class BatchAsTimeStepNILIF(spconv.SparseModule):
    """
    Wrapper so the neuron can be inserted directly into SparseSequential.
    Externally:  one SparseConvTensor in, one SparseConvTensor out.
    Internally:  split batch -> NILIF over T=2 -> merge batch.
    """
    def __init__(self, channels, D=4):
        super().__init__()
        # self.nilif = V_AdaNILIF(channels, D=D)
        # self.nilif = VC_AdaNILIF(channels, D=D)
        # self.nilif = learnableNILIF(channels, D=D)
        self.nilif = V_AdaNILIF(channels, D=D)

    def forward(self, x):
        xs = split_batch_to_timesteps(x)
        xs = self.nilif(xs)
        x = merge_timesteps_to_batch(xs)
        return x
    

# =========================
# Utilities for sparse tensor repacking
# =========================
def _repack_sparse_tensor_like(x, features=None, indices=None, batch_size=None):
    """
    Rebuild a SparseConvTensor while preserving as much metadata as possible.
    Needed because split/merge changes batch indices, so replace_feature is not enough.
    """
    new_x = spconv.SparseConvTensor(
        features if features is not None else x.features,
        indices if indices is not None else x.indices,
        x.spatial_shape,
        int(batch_size if batch_size is not None else x.batch_size),
    )
    # best-effort metadata copy
    for attr in ["indice_dict", "grid", "benchmark", "thrust_allocator", "timer"]:
        if hasattr(x, attr):
            try:
                setattr(new_x, attr, getattr(x, attr))
            except Exception:
                pass
    return new_x


def make_polarity_batch(x):
    """
    Input:
        x.features: [M, 8] = [pos4, neg4]
        x.indices : [M, 4], first col is batch id in [0, B-1]
    Output:
        SparseConvTensor with batch_size = 2B and channel = 4
        even batch ids   -> positive polarity
        odd  batch ids   -> negative polarity
    """
    feat = x.features
    idx = x.indices
    assert feat.size(1) == 8, f"Expected 8-dim input features, got {feat.size(1)}"

    feat_pos = feat[:, :4]
    feat_neg = feat[:, 4:]

    idx_pos = idx.clone()
    idx_neg = idx.clone()
    idx_pos[:, 0] = idx[:, 0] * 2
    idx_neg[:, 0] = idx[:, 0] * 2 + 1

    new_feat = torch.cat([feat_pos, feat_neg], dim=0)
    new_idx = torch.cat([idx_pos, idx_neg], dim=0).int()

    return _repack_sparse_tensor_like(x, features=new_feat, indices=new_idx, batch_size=x.batch_size * 2)


def split_batch_to_timesteps(x):
    """
    Convert a batch=2B sparse tensor into two sparse tensors of batch=B.
    Convention:
        even batch ids -> t=0 (positive polarity)
        odd  batch ids -> t=1 (negative polarity)
    """
    B2 = int(x.batch_size)
    assert B2 % 2 == 0, f"Expected even batch_size, got {B2}"
    B = B2 // 2

    idx = x.indices
    feat = x.features
    batch_ids = idx[:, 0]

    mask_t0 = (batch_ids % 2 == 0)
    mask_t1 = ~mask_t0

    feat_t0 = feat[mask_t0]
    feat_t1 = feat[mask_t1]

    idx_t0 = idx[mask_t0].clone()
    idx_t1 = idx[mask_t1].clone()
    idx_t0[:, 0] = torch.div(idx_t0[:, 0], 2, rounding_mode='trunc')
    idx_t1[:, 0] = torch.div(idx_t1[:, 0], 2, rounding_mode='trunc')

    x_t0 = _repack_sparse_tensor_like(x, features=feat_t0, indices=idx_t0.int(), batch_size=B)
    x_t1 = _repack_sparse_tensor_like(x, features=feat_t1, indices=idx_t1.int(), batch_size=B)
    return [x_t0, x_t1]


def merge_timesteps_to_batch(xs):
    """
    Inverse of split_batch_to_timesteps.
    xs = [x_t0, x_t1], each batch_size=B
    return batch_size=2B sparse tensor.
    """
    assert len(xs) == 2
    x_t0, x_t1 = xs
    B = int(x_t0.batch_size)
    assert int(x_t1.batch_size) == B

    feat0 = x_t0.features
    feat1 = x_t1.features
    idx0 = x_t0.indices.clone()
    idx1 = x_t1.indices.clone()

    idx0[:, 0] = idx0[:, 0] * 2
    idx1[:, 0] = idx1[:, 0] * 2 + 1

    new_feat = torch.cat([feat0, feat1], dim=0)
    new_idx = torch.cat([idx0, idx1], dim=0).int()

    return _repack_sparse_tensor_like(x_t0, features=new_feat, indices=new_idx, batch_size=B * 2)



