import torch
import torch.nn.functional as F
from torch import nn


# ISTA-Net+ (Zhang & Ghanem, CVPR 2018, DOI 10.1109/CVPR.2018.00196, arXiv:1706.07929), MRI compressed-sensing
# version with 9 phases, ported from https://github.com/jianzhangcs/ISTA-Net-PyTorch (Train_MRI_CS_ISTA_Net_plus.py).
# Deviations from the official code: it works on real-valued 1-channel images with an unnormalised FFT; here the
# image is complex in the repo's 2-channel representation and the FFT is the repo's orthonormal fft2c / ifft2c, so
# conv_D takes 2 input and conv_G 2 output channels. The paper's symmetry (constraint) loss term is not part of the
# repo's training loss and is left out; the per-phase learnable step size and soft threshold are
# kept, with the official init (0.5 and 0.01, xavier-normal convs). The forward operator is the repo's FFT + mask:
# every phase starts with the ISTA data step x <- x - lambda * F^H M (F x - F x0), which with the orthonormal FFT is
# the gradient step of ||M F x - y||^2 with step size lambda; written as x - lambda * (measured(x) - x0) with
# common.py's measured() = F^H M F (x0 is its own measured part).


class Phase(nn.Module):
    def __init__(self, in_channels, out_channels, filters):
        super().__init__()
        self.lambda_step = nn.Parameter(torch.tensor([0.5]))  # per-phase learnable step size (official init)
        self.soft_thr = nn.Parameter(torch.tensor([0.01]))  # per-phase learnable soft threshold (official init)
        self.conv_D = nn.Parameter(torch.empty(filters, in_channels, 3, 3))
        self.conv1_forward = nn.Parameter(torch.empty(filters, filters, 3, 3))
        self.conv2_forward = nn.Parameter(torch.empty(filters, filters, 3, 3))
        self.conv1_backward = nn.Parameter(torch.empty(filters, filters, 3, 3))
        self.conv2_backward = nn.Parameter(torch.empty(filters, filters, 3, 3))
        self.conv_G = nn.Parameter(torch.empty(out_channels, filters, 3, 3))
        for p in (self.conv_D, self.conv1_forward, self.conv2_forward, self.conv1_backward, self.conv2_backward,
                  self.conv_G):
            nn.init.xavier_normal_(p)  # official init

    def forward(self, x, x0, measured):
        # ISTA data step: x <- x - lambda * F^H M (F x - F x0). x, x0: (B, 2, H, W), measured: common.py.
        x = x - self.lambda_step * (measured(x) - x0)
        # nonlinear transform (ISTA-Net+): analysis conv_D, forward convs, soft threshold, backward convs, conv_G
        h = F.conv2d(x, self.conv_D, padding=1)
        f = F.conv2d(F.relu(F.conv2d(h, self.conv1_forward, padding=1)), self.conv2_forward, padding=1)
        t = torch.sign(f) * F.relu(f.abs() - self.soft_thr)  # soft threshold with the learnable threshold
        b = F.conv2d(F.relu(F.conv2d(t, self.conv1_backward, padding=1)), self.conv2_backward, padding=1)
        return x + F.conv2d(b, self.conv_G, padding=1)  # x_pred = x_input + x_G in the official code


class ISTANet(nn.Module):
    def __init__(self, phases, in_channels, out_channels, filters):
        super().__init__()
        self.phases = nn.ModuleList([Phase(in_channels, out_channels, filters) for _ in range(phases)])

    def forward(self, x, t, cond, measured):
        # x: (B, 2, H, W) zero-filled image (t = 0 and cond unused), measured: common.py. Returns the reconstruction
        # after all phases.
        x0 = x  # PhiTb in the official code: the zero-filled image
        for phase in self.phases:
            x = phase(x, x0, measured)
        return x
