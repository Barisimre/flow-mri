import math

import torch
import torch.nn.functional as F
from torch import nn

# DDPM U-Net (Ho et al. 2020, arXiv:2006.11239): residual blocks, a strided-conv down path, a nearest-neighbour up path,
# skip connections, single-head self-attention after every block on the levels in attention_levels (and in the
# middle). t and the n_cond scalars are embedded into one vector (sinusoidal + MLP for t, linear for cond) that every
# block gets. The output conv starts at zero, so the network outputs exactly 0 at init.
# Input H and W must be divisible by 2 ** (len(channel_mults) - 1).
# src/nets MODELS entry unet_flex: the UNet with the block choices as config keys (the paper: add, group, group, silu,
# no dropout, no zero init, time_scale 1000):
#     time_scale        t is multiplied by it before the sinusoidal embedding (frequencies 1 to 1e-4)
#     dropout           dropout probability between the two convs of every ResBlock (as DDPM / ADM)
#     conditioning      add: the embedding is added after the first conv. scale_shift: it gives (scale, shift) for the
#                       second norm, h = norm(h) (1 + scale) + shift (ADM). adaln_zero: scale_shift plus a gate on the
#                       block's output, h = gate * h; the embedding layer is zero-initialized, so every block starts as
#                       the identity (DiT)
#     block_norm        group: GroupNorm(32) in the ResBlocks; none: no normalization in the ResBlocks (attention keeps
#                       its GroupNorm)
#     out_norm          group: GroupNorm(32) before the output conv; none: no norm there
#     activation        silu or leaky_relu (slope 0.2), in the ResBlocks and before the output conv (the embedding MLP
#                       keeps SiLU)
#     zero_init_branch  the second conv of every ResBlock zero-initialized, so every block starts as the identity


def sinusoidal(t, dim):
    # (B,) -> (B, dim): sin and cos of log-spaced frequencies between 1 and 1 / 10000, the DDPM time embedding.
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = t[:, None] * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


ACTIVATIONS = {"silu": F.silu, "leaky_relu": lambda x: F.leaky_relu(x, 0.2)}


def norm(kind, channels):
    return nn.GroupNorm(32, channels) if kind == "group" else nn.Identity()


class ResBlock(nn.Module):
    # norm-act-conv, + condition, norm-act-dropout-conv, + skip (see the header for the options).

    def __init__(self, in_channels, out_channels, emb_dim, b):
        super().__init__()
        self.b = b
        self.act = ACTIVATIONS[b["activation"]]
        self.norm0 = norm(b["block_norm"], in_channels)
        self.conv0 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        parts = {"add": 1, "scale_shift": 2, "adaln_zero": 3}[b["conditioning"]]
        self.emb = nn.Linear(emb_dim, parts * out_channels)
        if b["conditioning"] == "adaln_zero":
            nn.init.zeros_(self.emb.weight)
            nn.init.zeros_(self.emb.bias)
        self.norm1 = norm(b["block_norm"], out_channels)
        self.dropout = nn.Dropout(b["dropout"])
        self.conv1 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        if b["zero_init_branch"]:
            nn.init.zeros_(self.conv1.weight)
            nn.init.zeros_(self.conv1.bias)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, emb):
        h = self.conv0(self.act(self.norm0(x)))
        e = self.emb(F.silu(emb))[:, :, None, None]
        if self.b["conditioning"] == "add":
            h = self.norm1(h + e)
        else:
            scale, shift = e.chunk(3, dim=1)[:2] if self.b["conditioning"] == "adaln_zero" else e.chunk(2, dim=1)
            h = self.norm1(h) * (1 + scale) + shift
        h = self.conv1(self.dropout(self.act(h)))
        if self.b["conditioning"] == "adaln_zero":
            h = e.chunk(3, dim=1)[2] * h
        return h + self.skip(x)


class Attention(nn.Module):
    # Single-head self-attention over the flattened feature map, GroupNorm on the input, residual output.

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q, k, v = (t.flatten(2).transpose(1, 2) for t in (q, k, v))  # (B, h * w, c)
        a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(c), dim=-1) @ v
        return x + self.proj(a.transpose(1, 2).reshape(b, c, h, w))


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    # Level i runs at resolution H / 2^i with channels * channel_mults[i] channels, blocks_per_level ResBlocks each.
    # Down: conv_in, then per level blocks + a 2x strided conv between levels; every block output is kept as a skip.
    # Middle: ResBlock, attention, ResBlock. Up: the mirror, each block consuming one skip of its level.
    # attention_levels: level indices that get an attention block after every ResBlock; the middle always has one.

    def __init__(self, in_channels, out_channels, channels, channel_mults, blocks_per_level, attention_levels,
                 n_cond, emb_dim, time_scale, dropout, conditioning, block_norm, out_norm, activation, zero_init_branch):
        super().__init__()
        b = dict(dropout=dropout, conditioning=conditioning, block_norm=block_norm, activation=activation,
                 zero_init_branch=zero_init_branch)
        self.widths = [channels * m for m in channel_mults]
        self.blocks_per_level = blocks_per_level
        self.emb_dim = emb_dim
        self.time_scale = time_scale
        self.act = ACTIVATIONS[activation]
        self.time = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.cond = nn.Linear(n_cond, emb_dim)

        self.conv_in = nn.Conv2d(in_channels, self.widths[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsample = nn.ModuleList()
        w = self.widths[0]
        for level, width in enumerate(self.widths):
            for _ in range(blocks_per_level):
                self.down.append(ResBlock(w, width, emb_dim, b))
                self.down_attn.append(Attention(width) if level in attention_levels else None)
                w = width
            if level < len(self.widths) - 1:
                self.downsample.append(Downsample(width))

        self.middle = nn.ModuleList([ResBlock(w, w, emb_dim, b), Attention(w), ResBlock(w, w, emb_dim, b)])

        self.up = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for level, width in reversed(list(enumerate(self.widths))):
            for _ in range(blocks_per_level):
                self.up.append(ResBlock(w + width, width, emb_dim, b))
                self.up_attn.append(Attention(width) if level in attention_levels else None)
                w = width
            if level > 0:
                self.upsample.append(Upsample(width))

        self.norm_out = norm(out_norm, self.widths[0])
        self.conv_out = nn.Conv2d(self.widths[0], out_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)  # the network outputs exactly 0 at init
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t, cond, measured):
        # x: (B, in_channels, H, W), t: (B,) flow time, cond: (B, n_cond) scalar conditions. measured (flow.velocity,
        # the data's measured k-space part) unused: the U-Net has no data-consistency step inside.
        # Returns (B, out_channels, H, W).
        emb = self.time(sinusoidal(t * self.time_scale, self.emb_dim)) + self.cond(cond)
        x = self.conv_in(x)
        skips = []
        i = 0
        for level in range(len(self.widths)):
            for _ in range(self.blocks_per_level):
                x = self.down[i](x, emb)
                if self.down_attn[i] is not None:
                    x = self.down_attn[i](x)
                skips.append(x)
                i += 1
            if level < len(self.widths) - 1:
                x = self.downsample[level](x)
        x = self.middle[0](x, emb)
        x = self.middle[1](x)
        x = self.middle[2](x, emb)
        i = 0
        j = 0
        for level in reversed(range(len(self.widths))):
            for _ in range(self.blocks_per_level):
                x = self.up[i](torch.cat([x, skips.pop()], dim=1), emb)
                if self.up_attn[i] is not None:
                    x = self.up_attn[i](x)
                i += 1
            if level > 0:
                x = self.upsample[j](x)
                j += 1
        return self.conv_out(self.act(self.norm_out(x)))

