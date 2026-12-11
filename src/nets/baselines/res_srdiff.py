import math

import torch
import torch.nn.functional as F
from torch import nn

# Res-SRDiff network (Safari et al., Phys. Med. Biol. 2025, DOI 10.1088/1361-6560/ade049, arXiv:2503.01576): the
# ResShift U-Net with Swin layers (UNetModelSwin), ported from https://github.com/mosaf/Res-SRDiff (script/networks/
# unet.py, swin_transformer.py, basic_ops.py, commit 2a0e0a8). The residual-shift diffusion itself is src/resshift.py.
# Only the branches the official configuration uses are ported (2D, conv resampling, no scale-shift norm, no
# resblock up/down, no fp16, lq on the same grid so the feature extractor is the identity, no mask condition).
# Deviations from the official code:
#   - 2 channels (real, imag) instead of 1, so the first conv takes 4 (x_t and the LR condition) instead of 2.
#   - The LR condition is measured(x_t): under the repo's hard DC the measured k-space of x_t is the data at every step
#     (src/resshift.py), so measured(x_t) = x0, the zero-filled LR image, which is the official lq.
#   - The shifted-window attention mask is computed in forward instead of stored as a buffer (same values). It is
#     ported literally, including the official indexing (img_mask[:, h, w, :] on a (1, 1, H, W) tensor and the
#     permute after window_partition), which does not give the standard Swin mask.
#   - timm's trunc_normal_ from torch.nn.init (same bounds); DropPath not needed (drop_path 0 in every layer).


def norm(channels):
    # official normalization(): GroupNorm32 with 32 groups
    return nn.GroupNorm(32, channels)


def timestep_embedding(t, dim, max_period=10000):
    # official sinusoidal embedding of the (integer) timestep index
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, channels, emb_channels, dropout, out_channels):
        super().__init__()
        self.in_layers = nn.Sequential(norm(channels), nn.SiLU(), nn.Conv2d(channels, out_channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, out_channels))
        self.out_layers = nn.Sequential(norm(out_channels), nn.SiLU(), nn.Dropout(dropout),
                                        nn.Conv2d(out_channels, out_channels, 3, padding=1))
        nn.init.zeros_(self.out_layers[-1].weight)  # official zero_module
        nn.init.zeros_(self.out_layers[-1].bias)
        self.skip = nn.Identity() if out_channels == channels else nn.Conv2d(channels, out_channels, 1)

    def forward(self, x, emb):
        h = self.in_layers(x) + self.emb_layers(emb)[..., None, None]
        return self.skip(x) + self.out_layers(h)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x, emb):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x, emb):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


def window_partition(x, ws):
    # (B, C, H, W) -> (B nW, ws, ws, C)
    B, C, H, W = x.shape
    x = x.view(B, C, H // ws, ws, W // ws, ws)
    return x.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, ws, ws, C)


def window_reverse(windows, ws, H, W):
    # (B nW, ws, ws, C) -> (B, C, H, W)
    B = int(windows.shape[0] / (H * W / ws / ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, -1, H, W)


class WindowAttention(nn.Module):
    def __init__(self, dim, ws, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, num_heads))
        coords = torch.flatten(torch.stack(torch.meshgrid([torch.arange(ws), torch.arange(ws)], indexing="ij")), 1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x, mask):
        B_, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N, N, -1)
        attn = attn + bias.permute(2, 0, 1)[None]
        if mask is not None:
            nW = mask.shape[0]
            attn = (attn.view(B_ // nW, nW, self.num_heads, N, N) + mask[None, :, None]).view(-1, self.num_heads, N, N)
        x = (attn.softmax(dim=-1) @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


class SwinBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, ws, shift, mlp_ratio):
        super().__init__()
        if min(input_resolution) <= ws:  # official: no window partition if the window is larger than the input
            shift, ws = 0, min(input_resolution)
        self.ws, self.shift = ws, shift
        self.norm1 = norm(dim)
        self.attn = WindowAttention(dim, ws, num_heads)
        self.norm2 = norm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, dim, 1))

    def attn_mask(self, H, W, device):
        # official calculate_mask, ported literally (see the header)
        ws, s = self.ws, self.shift
        img_mask = torch.zeros((1, 1, H, W))
        cnt = 0
        for h in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
            for w in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, ws).permute(0, 2, 3, 1).contiguous().view(-1, ws * ws)
        m = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0).to(device)

    def forward(self, x):
        B, C, H, W = x.shape
        ws, s = self.ws, self.shift
        h = self.norm1(x)
        if s > 0:
            h = torch.roll(h, shifts=(-s, -s), dims=(2, 3))
        windows = window_partition(h, ws).view(-1, ws * ws, C)
        windows = self.attn(windows, self.attn_mask(H, W, x.device) if s > 0 else None)
        h = window_reverse(windows.view(-1, ws, ws, C), ws, H, W)
        if s > 0:
            h = torch.roll(h, shifts=(s, s), dims=(2, 3))
        x = x + h
        return x + self.mlp(self.norm2(x))


class SwinLayer(nn.Module):
    # official BasicLayer with patch_size 1 and patch_norm False: 1x1 conv embed, depth blocks (shift 0 / ws // 2
    # alternating), 1x1 conv unembed
    def __init__(self, in_chans, embed_dim, num_heads, ws, depth, img_size, mlp_ratio):
        super().__init__()
        self.embed = nn.Conv2d(in_chans, embed_dim, 1)
        self.blocks = nn.ModuleList([SwinBlock(embed_dim, (img_size, img_size), num_heads, ws,
                                               0 if i % 2 == 0 else ws // 2, mlp_ratio) for i in range(depth)])
        self.unembed = nn.Conv2d(embed_dim, in_chans, 1)

    def forward(self, x, emb):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.unembed(x)


class Sequence(nn.ModuleList):
    # official TimestepEmbedSequential: every layer gets (x, emb)
    def forward(self, x, emb):
        for layer in self:
            x = layer(x, emb)
        return x


class Conv(nn.Conv2d):
    # the input conv inside a Sequence
    def __init__(self, c_in, c_out):
        super().__init__(c_in, c_out, 3, padding=1)

    def forward(self, x, emb):
        return super().forward(x)


class ResSRDiffUNet(nn.Module):
    def __init__(self, image_size, in_channels, model_channels, out_channels, num_res_blocks, attention_resolutions,
                 dropout, channel_mult, num_heads, swin_depth, swin_embed_dim, window_size, mlp_ratio):
        super().__init__()
        self.model_channels = model_channels
        emb = model_channels * 4
        self.time_embed = nn.Sequential(nn.Linear(model_channels, emb), nn.SiLU(), nn.Linear(emb, emb))
        swin = lambda ch, ds: SwinLayer(ch, swin_embed_dim, num_heads, window_size, swin_depth, ds, mlp_ratio)

        ch = model_channels * channel_mult[0]
        self.input_blocks = nn.ModuleList([Sequence([Conv(2 * in_channels, ch)])])  # x_t and the LR condition
        chans, ds = [ch], image_size
        for level, mult in enumerate(channel_mult):
            for j in range(num_res_blocks[level]):
                layers = [ResBlock(ch, emb, dropout, model_channels * mult)]
                ch = model_channels * mult
                if ds in attention_resolutions and j == 0:
                    layers.append(swin(ch, ds))
                self.input_blocks.append(Sequence(layers))
                chans.append(ch)
            if level != len(channel_mult) - 1:
                self.input_blocks.append(Sequence([Downsample(ch)]))
                chans.append(ch)
                ds //= 2

        self.middle_block = Sequence([ResBlock(ch, emb, dropout, ch), swin(ch, ds), ResBlock(ch, emb, dropout, ch)])

        self.output_blocks = nn.ModuleList()
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks[level] + 1):
                layers = [ResBlock(ch + chans.pop(), emb, dropout, model_channels * mult)]
                ch = model_channels * mult
                if ds in attention_resolutions and i == 0:
                    layers.append(swin(ch, ds))
                if level and i == num_res_blocks[level]:
                    layers.append(Upsample(ch))
                    ds *= 2
                self.output_blocks.append(Sequence(layers))

        self.out = nn.Sequential(norm(ch), nn.SiLU(), nn.Conv2d(ch, out_channels, 3, padding=1))

    def forward(self, x, t, cond, measured):
        # x: (B, 2, H, W) x_t, t: (B,) timestep index (src/resshift.py), cond unused, measured: common.py.
        # Returns the predicted HR image (official predict_type xstart).
        emb = self.time_embed(timestep_embedding(t, self.model_channels))
        h = torch.cat([x, measured(x)], dim=1)
        hs = []
        for block in self.input_blocks:
            h = block(h, emb)
            hs.append(h)
        h = self.middle_block(h, emb)
        for block in self.output_blocks:
            h = block(torch.cat([h, hs.pop()], dim=1), emb)
        return self.out(h)

