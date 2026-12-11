import torch
import torch.nn.functional as F
from torch import nn

from src.nets.baselines.common import center_kspace_crop

# T2Net (Feng et al., MICCAI 2021, arXiv:2106.06742), ported from https://github.com/chunmeifeng/T2Net (models/T2net.py,
# models/common.py, commit 5a4f8fc) with the settings of ixi_train_t2net.py (n_resblocks 8, n_feats 64, res_scale 0.1,
# 5 x 5 heads, 3 x 3 convs, upscale 2, late upsampling). Two branches on the LR image: the SR branch (head1, body1) and
# the reconstruction branch (head2, body2); after every ResBlock pair the transformer matches each 3 x 3 patch of the
# SR features (Q) against all patches of the reconstruction features (K = V), copies the best match (hard argmax of
# the cosine similarity), and adds it to the SR features gated by the similarity: x1 += conv1x1([x1, T]) * S.
# The SR features are upsampled x2 by a conv + PixelShuffle tail (official Upsampler) and a 3 x 3 conv.
# Deviations from the official code:
#   - 2 channels (real, imag) instead of 1 magnitude channel.
#   - LR input and HR output on the repo's grids: the input is the central lr_size block of the k-space of x (the
#     zero-filled HR image, so exactly the measured LR data) on the LR grid; the x2 output (2h x 2w, finer than the HR
#     grid) is resampled to the HR grid of x by a centered k-space crop. Both scaled by sqrt(n_out / n_in) so the
#     orthonormal FFT keeps the image intensity. The official input is the LR image itself and the output stays x2.
#   - The reconstruction-branch output (b_tail, trained in the official code with 0.2 L1 against the LR image) is left
#     out: the repo loss is on the final output only, so b_tail would get no gradient. body2 still feeds the transformer.
#   - The trailing conv appended to body1 / body2 in the official code is never applied there and is left out.
#   - The patch search is computed in chunks of query positions without gradient and the similarity of the best match
#     is recomputed with gradient: the same values and the same gradient as the official torch.max over the full
#     (HW x HW) matrix (max passes the gradient only to the argmax entry), without storing that matrix.

SEARCH_CHUNK = 2048  # query positions per chunk of the patch search (memory only, no effect on the result)


def conv(c_in, c_out, kernel_size):
    # official common.default_conv
    return nn.Conv2d(c_in, c_out, kernel_size, padding=kernel_size // 2)


class ResBlock(nn.Module):
    # official common.ResBlock (EDSR) with bn False: x + res_scale * conv(relu(conv(x)))
    def __init__(self, n_feats, kernel_size, res_scale):
        super().__init__()
        self.body = nn.Sequential(conv(n_feats, n_feats, kernel_size), nn.ReLU(True), conv(n_feats, n_feats, kernel_size))
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


def transfer(V, K, Q):
    # official Transformer.forward(V, K, Q): returns S (B, 1, H, W), the cosine similarity of each Q patch with its best
    # matching K patch, and T (B, C, H, W), the V patches at those matches folded back (overlaps averaged over 3 x 3)
    B, C, H, W = Q.shape
    q = F.normalize(F.unfold(Q, kernel_size=3, padding=1), dim=1)  # (B, C*9, HW)
    k = F.normalize(F.unfold(K, kernel_size=3, padding=1), dim=1)
    with torch.no_grad():
        arg = torch.cat([torch.bmm(k.transpose(1, 2), q[..., s:s + SEARCH_CHUNK]).argmax(dim=1)
                         for s in range(0, H * W, SEARCH_CHUNK)], dim=1)  # (B, HW): best K patch per Q patch
    pick = lambda u: torch.gather(u, 2, arg[:, None, :].expand(-1, u.shape[1], -1))
    S = (pick(k) * q).sum(dim=1).view(B, 1, H, W)
    T = F.fold(pick(F.unfold(V, kernel_size=3, padding=1)), output_size=(H, W), kernel_size=3, padding=1) / 9
    return S, T


class T2Net(nn.Module):
    def __init__(self, in_channels, out_channels, lr_size, n_resblocks, n_feats, res_scale, head_kernel_size,
                 kernel_size):
        super().__init__()
        self.lr_size = lr_size
        self.head1 = conv(in_channels, n_feats, head_kernel_size)
        self.head2 = conv(in_channels, n_feats, head_kernel_size)
        self.body1 = nn.ModuleList([ResBlock(n_feats, kernel_size, res_scale) for _ in range(n_resblocks)])
        self.body2 = nn.ModuleList([ResBlock(n_feats, kernel_size, res_scale) for _ in range(n_resblocks)])
        self.conv1 = nn.ModuleList([nn.Conv2d(2 * n_feats, n_feats, kernel_size=1) for _ in range(n_resblocks)])
        # official late-upsampling tail, upscale_factor 2: Upsampler (conv to 4 n_feats, PixelShuffle 2), then a conv
        self.tail = nn.Sequential(conv(n_feats, 4 * n_feats, 3), nn.PixelShuffle(2), conv(n_feats, out_channels, kernel_size))

    def forward(self, x, t, cond, measured):
        # x: (B, 2, H, W) zero-filled HR image (t, cond and measured unused; data.pad_to_multiple 1, so x is the true grid)
        lr = center_kspace_crop(x, self.lr_size)
        x1, x2 = self.head1(lr), self.head2(lr)
        res1 = x1
        for body1, body2, conv1 in zip(self.body1, self.body2, self.conv1):
            x1, x2 = body1(x1), body2(x2)
            S, T = transfer(x2, x2, x1)
            x1 = x1 + conv1(torch.cat([x1, T], dim=1)) * S
        return center_kspace_crop(self.tail(x1 + res1), x.shape[-2:])
