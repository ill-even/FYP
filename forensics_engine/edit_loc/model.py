"""EDIT-LOC network. Shared by the app and notebooks/04_edit_localizer_trainer.ipynb (the notebook inlines this
file, so training and inference build the exact same model).

Input: RGB in [0, 1]. Two streams enter the encoder together:
  * the RGB image (ImageNet-normalised), for semantic context (faces, signs, objects that were swapped)
  * 3 SRM noise residuals (Fridrich & Kodovsky 2012, the filters RGB-N used for splicing): they suppress
    content and keep the high-frequency noise, which differs between camera pixels and pixels a diffusion
    model or a paste produced
Encoder: torchvision EfficientNet-B0 (ImageNet weights at training time) with a 6-channel stem.
Decoder: U-Net style, outputs a full-resolution "edited" logit map.
Detection head: image-level logit from the bottleneck features plus the map's strongest responses.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_SRM = [
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
]
_SRM_NORM = [4.0, 12.0, 2.0]
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]
SKIP_IDX = (1, 2, 3, 5, 7)          # EfficientNet-B0 feature stages at strides 2, 4, 8, 16, 32
SKIP_CH = (16, 24, 40, 112, 320)


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class EditLocNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import efficientnet_b0
        enc = efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None).features[:8]
        old = enc[0][0]
        stem = nn.Conv2d(6, old.out_channels, 3, stride=2, padding=1, bias=False)
        with torch.no_grad():
            stem.weight[:, :3] = old.weight
            stem.weight[:, 3:] = old.weight.mean(1, keepdim=True) * 0.5
        enc[0][0] = stem
        self.encoder = enc
        k = torch.tensor(_SRM, dtype=torch.float32) / torch.tensor(_SRM_NORM).view(3, 1, 1)
        self.register_buffer("srm", k.unsqueeze(1))                       # [3, 1, 5, 5], applied to luminance
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1))
        self.up4 = _Up(320, 112, 128)
        self.up3 = _Up(128, 40, 64)
        self.up2 = _Up(64, 24, 48)
        self.up1 = _Up(48, 16, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.det = nn.Sequential(nn.Linear(2 * 320 + 2, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 1))

    def _inputs(self, x):
        gray = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]) * 255.0
        noise = F.conv2d(gray, self.srm, padding=2).clamp(-3, 3) / 3.0      # SRM truncation T=3
        return torch.cat([(x - self.mean) / self.std, noise], 1)

    def forward(self, x):
        """x: [B, 3, H, W] RGB in [0, 1]. Returns (mask_logits [B, 1, H, W], det_logit [B])."""
        h, w = x.shape[-2:]
        f = self._inputs(x)
        skips = []
        for i, stage in enumerate(self.encoder):
            f = stage(f)
            if i in SKIP_IDX:
                skips.append(f)
        s1, s2, s3, s4, s5 = skips
        d = self.up1(self.up2(self.up3(self.up4(s5, s4), s3), s2), s1)
        mask = F.interpolate(self.head(d), size=(h, w), mode="bilinear", align_corners=False)
        flat = mask.flatten(1)
        k = max(1, flat.shape[1] // 100)
        stats = torch.stack([flat.max(1).values, flat.topk(k, dim=1).values.mean(1)], 1)
        g = torch.cat([s5.mean((2, 3)), s5.amax((2, 3)), stats], 1)
        return mask, self.det(g).squeeze(1)
