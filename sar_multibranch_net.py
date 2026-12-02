"""Multi-branch SAR tamper-localization network for 256 x 256 inputs.

The network has four explicit components: spatial encoding, non-subsampled
Haar-detail encoding, adaptive directional ASC encoding, and window attention
at the 32 x 32 bottleneck.  ``return_logits=True`` is required for training
with BCEWithLogitsLoss.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int, max_groups: int = 8) -> int:
    """Largest valid GroupNorm group count not exceeding ``max_groups``."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, act=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.GroupNorm(_groups(out_ch), out_ch),
        ]
        if act:
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


def _line_mask(kernel_size: int, angle_deg: float, relative_length: float) -> torch.Tensor:
    center = (kernel_size - 1) / 2.0
    yy, xx = torch.meshgrid(torch.arange(kernel_size), torch.arange(kernel_size), indexing="ij")
    x, y = xx.float() - center, yy.float() - center
    theta = math.radians(angle_deg)
    dx, dy = math.cos(theta), math.sin(theta)
    perpendicular = torch.abs(-dy * x + dx * y)
    longitudinal = dx * x + dy * y
    sigma = max(0.8, kernel_size / 8.0)
    mask = torch.exp(-(perpendicular.square()) / (2.0 * sigma * sigma))
    mask = mask * (torch.abs(longitudinal) <= center * relative_length).float()
    return mask / mask.sum().clamp_min(1e-6)


def build_asc_bank(kernel_size=5, lengths=(0.4, 0.75, 1.1), angles=(-45, 0, 45, 90)):
    """Return M independent directional priors with shape [M, 1, k, k]."""
    return torch.stack([_line_mask(kernel_size, angle, length) for length in lengths for angle in angles]).unsqueeze(1)


class AdaptiveDirectionalASC(nn.Module):
    """Independent directional convolutions followed by spatial softmax fusion.

    Unlike summing modulated kernels, each ASC direction has independent
    weights and its own feature tensor.  The fusion map is normalized across
    directions at every spatial location, making the selected direction
    inspectable during experiments.
    """

    def __init__(self, in_ch, out_ch, kernel_size=5, stride=1, padding=2):
        super().__init__()
        bank = build_asc_bank(kernel_size)
        self.register_buffer("asc_bank", bank)
        self.num_directions = bank.shape[0]
        self.weight = nn.Parameter(torch.empty(self.num_directions, out_ch, in_ch, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_ch))
        self.stride, self.padding = stride, padding
        self.gate = nn.Sequential(
            nn.Conv2d(self.num_directions * out_ch, out_ch, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_ch, self.num_directions, 1, bias=True),
        )

    def forward(self, x):
        direction_features = []
        for index in range(self.num_directions):
            modulated_weight = self.weight[index] * self.asc_bank[index]
            direction_features.append(F.conv2d(x, modulated_weight, bias=None, stride=self.stride, padding=self.padding))
        stacked = torch.stack(direction_features, dim=1)  # [B, M, C, H, W]
        gate_input = torch.cat(direction_features, dim=1)
        weights = torch.softmax(self.gate(gate_input), dim=1).unsqueeze(2)
        return (stacked * weights).sum(dim=1) + self.bias.view(1, -1, 1, 1)


class ASCBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            AdaptiveDirectionalASC(in_ch, out_ch, stride=stride),
            nn.GroupNorm(_groups(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class NonSubsampledHaarSplit(nn.Module):
    """Two-dimensional non-subsampled Haar-like low/detail decomposition."""

    def __init__(self, levels=2):
        super().__init__()
        self.levels = levels
        low = torch.tensor([[1.0, 1.0], [1.0, 1.0]]) / 4.0
        lh = torch.tensor([[-1.0, -1.0], [1.0, 1.0]]) / 2.0
        hl = torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]) / 2.0
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) / 2.0
        self.register_buffer("low_kernel", low.view(1, 1, 2, 2))
        self.register_buffer("detail_kernel", torch.stack([lh, hl, hh]).unsqueeze(1))

    @staticmethod
    def _depthwise(x, kernel, dilation):
        channels = x.shape[1]
        weight = kernel.repeat(channels, 1, 1, 1)
        # A dilated 2x2 kernel has an even effective width.  Explicit
        # asymmetric padding preserves the exact HxW shape at every level.
        left_top = dilation // 2
        right_bottom = dilation - left_top
        x = F.pad(x, (left_top, right_bottom, left_top, right_bottom))
        return F.conv2d(x, weight, padding=0, dilation=dilation, groups=channels)

    def forward(self, x):
        low, details = x, []
        for level in range(self.levels):
            dilation = 2 ** level
            detail = self._depthwise(low, self.detail_kernel, dilation)
            # Output order is channel-major: [LH(c0), HL(c0), HH(c0), ...].
            details.append(detail)
            low = self._depthwise(low, self.low_kernel, dilation)
        return low, torch.cat(details, dim=1)


class WindowAttentionMixer(nn.Module):
    """Local-window transformer with learnable within-window position encoding."""

    def __init__(self, dim, window_size=8, num_heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.window_size = window_size
        self.position = nn.Parameter(torch.zeros(1, window_size * window_size, dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        batch, channels, height, width = x.shape
        ws = self.window_size
        pad_h, pad_w = (ws - height % ws) % ws, (ws - width % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        padded_h, padded_w = x.shape[-2:]
        windows = x.view(batch, channels, padded_h // ws, ws, padded_w // ws, ws)
        windows = windows.permute(0, 2, 4, 3, 5, 1).reshape(-1, ws * ws, channels)
        seq = windows + self.position
        attn_input = self.norm1(seq)
        attended, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        seq = seq + attended
        seq = seq + self.mlp(self.norm2(seq))
        x = seq.reshape(batch, padded_h // ws, padded_w // ws, ws, ws, channels)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, padded_h, padded_w)
        return x[..., :height, :width]


class CrossGatedFusion(nn.Module):
    """Spatial/channel gates exchange information between spatial and frequency branches."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(ConvGNAct(2 * channels, channels, k=1, p=0), nn.Conv2d(channels, 2 * channels, 1), nn.Sigmoid())
        self.fuse = ConvGNAct(2 * channels, channels, k=3, p=1)
        self.shortcut = ConvGNAct(2 * channels, channels, k=1, p=0, act=False)

    def forward(self, spatial, frequency):
        spatial_gate, frequency_gate = self.gate(torch.cat([spatial, frequency], dim=1)).chunk(2, dim=1)
        enhanced = torch.cat([spatial * frequency_gate, frequency * spatial_gate], dim=1)
        raw = torch.cat([spatial, frequency], dim=1)
        return F.gelu(self.fuse(enhanced) + self.shortcut(raw))


class FrequencyEncoder(nn.Module):
    def __init__(self, in_ch, channels, nswt_levels):
        super().__init__()
        c1, c2, c3, c4 = channels
        high_ch = in_ch * 3 * nswt_levels
        self.low = nn.ModuleList([ConvGNAct(in_ch, c1), ConvGNAct(c1, c2, s=2), ConvGNAct(c2, c3, s=2), ConvGNAct(c3, c4, s=2)])
        self.high = nn.ModuleList([ConvGNAct(high_ch, c1), ConvGNAct(c1, c2, s=2), ConvGNAct(c2, c3, s=2), ConvGNAct(c3, c4, s=2)])
        self.fuse = nn.ModuleList([ConvGNAct(2 * c, c, k=1, p=0) for c in channels])

    def forward(self, low, high):
        outputs = []
        for low_layer, high_layer, fuse_layer in zip(self.low, self.high, self.fuse):
            low, high = low_layer(low), high_layer(high)
            outputs.append(fuse_layer(torch.cat([low, high], dim=1)))
        return outputs


class SARMultiBranchTamperNet(nn.Module):
    """SAR tamper localizer designed for 256 x 256 images.

    With ``return_aux=True`` the output dictionary additionally exposes two
    decoder heads and one localization head for each encoder branch.  The
    default preserves the tensor-only training/test interface.
    """

    def __init__(self, in_channels=1, base_channels=24, nswt_levels=2, return_logits=False, return_aux=False, window_size=8):
        super().__init__()
        self.return_logits, self.return_aux = return_logits, return_aux
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        channels = (c1, c2, c3, c4)

        self.stem = ConvGNAct(in_channels, c1)
        self.asc1, self.asc2 = ASCBlock(c1, c1), ASCBlock(c1, c2, stride=2)
        self.asc3, self.asc4 = ASCBlock(c2, c3, stride=2), ASCBlock(c3, c4, stride=2)

        self.wavelet = NonSubsampledHaarSplit(nswt_levels)
        self.frequency = FrequencyEncoder(in_channels, channels, nswt_levels)
        self.context = WindowAttentionMixer(c4, window_size=window_size, num_heads=4)
        self.deep_fusion = CrossGatedFusion(c4)
        self.skip3, self.skip2, self.skip1 = CrossGatedFusion(c3), CrossGatedFusion(c2), CrossGatedFusion(c1)

        self.up3 = ConvGNAct(c4, c3)
        self.up2 = ConvGNAct(c3, c2)
        self.up1 = ConvGNAct(c2, c1)
        self.refine = nn.Sequential(ConvGNAct(c1, c1), ConvGNAct(c1, c1))
        self.head = nn.Conv2d(c1, 1, 1)
        self.aux64 = nn.Conv2d(c3, 1, 1)
        self.aux128 = nn.Conv2d(c2, 1, 1)
        self.spatial_branch_head = nn.Conv2d(c4, 1, 1)
        self.frequency_branch_head = nn.Conv2d(c4, 1, 1)

    @staticmethod
    def _up_to(x, reference):
        return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        input_size = x.shape[-2:]
        s1 = self.asc1(self.stem(x))
        s2, s3, s4 = self.asc2(s1), None, None
        s3 = self.asc3(s2)
        s4 = self.asc4(s3)

        low, high = self.wavelet(x)
        f1, f2, f3, f4 = self.frequency(low, high)
        frequency_context = self.context(f4)
        deep = self.deep_fusion(s4, frequency_context)

        y3 = self.up3(self._up_to(deep, s3)) + self.skip3(s3, f3)
        y2 = self.up2(self._up_to(y3, s2)) + self.skip2(s2, f2)
        y1 = self.up1(self._up_to(y2, s1)) + self.skip1(s1, f1)
        logits = self.head(self.refine(y1))
        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)

        if self.return_aux:
            return {
                "logits": logits,
                "aux_64": F.interpolate(self.aux64(y3), size=input_size, mode="bilinear", align_corners=False),
                "aux_128": F.interpolate(self.aux128(y2), size=input_size, mode="bilinear", align_corners=False),
                "spatial_branch": F.interpolate(self.spatial_branch_head(s4), size=input_size, mode="bilinear", align_corners=False),
                "frequency_branch": F.interpolate(self.frequency_branch_head(frequency_context), size=input_size, mode="bilinear", align_corners=False),
            }
        return logits if self.return_logits else torch.sigmoid(logits)


if __name__ == "__main__":
    model = SARMultiBranchTamperNet(in_channels=1, base_channels=24, return_logits=True)
    output = model(torch.randn(2, 1, 256, 256))
    print("output shape:", output.shape)
