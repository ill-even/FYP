"""TamperNetTwoStream (ELA v2 CNN) -- architecture copied exactly from the
FYP_ELA_v2 notebook so the saved state dict loads with strict=True, plus the
multi-scale sliding-window scanner used at inference.

Input tensor: 4 channels = BGR image scaled to [0,1] (OpenCV order, as in
training) + hop-normalised ELA z-map, divided by 5 and clipped to [-1, 1].
"""
import os
import pickle

import cv2
import numpy as np
import torch
import torch.nn as nn

_DIR = os.path.dirname(os.path.abspath(__file__))


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class TamperNetTwoStream(nn.Module):
    """Two encoder streams (RGB and ELA z-map) fused by concatenation at every
    scale, U-Net style decoder, plus a classification head."""

    def __init__(self):
        super().__init__()
        self.rgb1 = conv_block(3, 16);   self.rgb_pool1 = nn.MaxPool2d(2)
        self.rgb2 = conv_block(16, 32);  self.rgb_pool2 = nn.MaxPool2d(2)
        self.rgb3 = conv_block(32, 64);  self.rgb_pool3 = nn.MaxPool2d(2)
        self.rgb4 = conv_block(64, 128); self.rgb_pool4 = nn.MaxPool2d(2)

        self.ela1 = conv_block(1, 16);   self.ela_pool1 = nn.MaxPool2d(2)
        self.ela2 = conv_block(16, 32);  self.ela_pool2 = nn.MaxPool2d(2)
        self.ela3 = conv_block(32, 64);  self.ela_pool3 = nn.MaxPool2d(2)
        self.ela4 = conv_block(64, 128); self.ela_pool4 = nn.MaxPool2d(2)

        self.bottleneck = conv_block(256, 512)

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = conv_block(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = conv_block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = conv_block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = conv_block(64, 32)
        self.mask_out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        rgb, ela = x[:, :3], x[:, 3:4]

        r1 = self.rgb1(rgb);   rp1 = self.rgb_pool1(r1)
        z1 = self.ela1(ela);   zp1 = self.ela_pool1(z1)
        f1 = torch.cat([r1, z1], dim=1)

        r2 = self.rgb2(rp1);   rp2 = self.rgb_pool2(r2)
        z2 = self.ela2(zp1);   zp2 = self.ela_pool2(z2)
        f2 = torch.cat([r2, z2], dim=1)

        r3 = self.rgb3(rp2);   rp3 = self.rgb_pool3(r3)
        z3 = self.ela3(zp2);   zp3 = self.ela_pool3(z3)
        f3 = torch.cat([r3, z3], dim=1)

        r4 = self.rgb4(rp3);   rp4 = self.rgb_pool4(r4)
        z4 = self.ela4(zp3);   zp4 = self.ela_pool4(z4)
        f4 = torch.cat([r4, z4], dim=1)

        b = self.bottleneck(torch.cat([rp4, zp4], dim=1))
        cls_logit = self.cls_head(b)

        d4 = self.dec4(torch.cat([self.up4(b), f4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))
        mask_logit = self.mask_out(d1)
        return cls_logit.squeeze(1), mask_logit.squeeze(1)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tampernet(device=None):
    """Returns (model, inference_config)."""
    device = pick_device() if device is None else device
    with open(os.path.join(_DIR, "tampernet_inference_config.pkl"), "rb") as f:
        cfg = pickle.load(f)
    model = TamperNetTwoStream().to(device)
    state = torch.load(os.path.join(_DIR, "tampernet_twostream.pt"), map_location=device)
    model.load_state_dict(state)   # strict: fails loudly if the architecture ever drifts
    model.eval()
    return model, cfg


@torch.no_grad()
def scan_sliding_window(img_bgr, z_map, model, device, crop_fracs=(0.35, 0.5, 0.7, 0.9, 1.0),
                        stride_frac=0.5, patch_size=224, batch_size=16):
    """Multi-scale sliding-window scan (same procedure as the notebook's
    scan_image_for_tampering_twostream, but batched).

    img_bgr : uint8 HxWx3 at working resolution
    z_map   : float HxW ELA z-map at the same resolution
    Returns (prob_map HxW float32, max_window_probability float)
    """
    h, w = img_bgr.shape[:2]
    img_norm = img_bgr.astype(np.float32) / 255.0
    z_norm = np.clip(z_map.astype(np.float32) / 5.0, -1, 1)

    prob_accum = np.zeros((h, w), dtype=np.float32)
    count_accum = np.zeros((h, w), dtype=np.float32)
    cls_scores = []

    # 1) enumerate all windows
    windows = []
    for frac in crop_fracs:
        crop_w = max(patch_size // 4, int(w * frac))
        crop_h = max(patch_size // 4, int(h * frac))
        stride_x = max(1, int(crop_w * stride_frac))
        stride_y = max(1, int(crop_h * stride_frac))
        ys = list(range(0, max(1, h - crop_h + 1), stride_y))
        xs = list(range(0, max(1, w - crop_w + 1), stride_x))
        if not ys or ys[-1] + crop_h < h:
            ys.append(max(0, h - crop_h))
        if not xs or xs[-1] + crop_w < w:
            xs.append(max(0, w - crop_w))
        for y0 in ys:
            for x0 in xs:
                windows.append((y0, min(h, y0 + crop_h), x0, min(w, x0 + crop_w)))

    # 2) run them in batches
    model.eval()
    for start in range(0, len(windows), batch_size):
        chunk = windows[start:start + batch_size]
        batch = []
        for (y0, y1, x0, x1) in chunk:
            img_rs = cv2.resize(img_norm[y0:y1, x0:x1], (patch_size, patch_size))
            z_rs = cv2.resize(z_norm[y0:y1, x0:x1], (patch_size, patch_size))
            batch.append(np.concatenate([img_rs, z_rs[..., None]], axis=-1).transpose(2, 0, 1))
        x_tensor = torch.from_numpy(np.stack(batch)).float().to(device)
        cls_logit, mask_logit = model(x_tensor)
        cls_probs = torch.sigmoid(cls_logit).cpu().numpy()
        mask_probs = torch.sigmoid(mask_logit).cpu().numpy()
        for k, (y0, y1, x0, x1) in enumerate(chunk):
            cls_scores.append(float(cls_probs[k]))
            resized = cv2.resize(mask_probs[k], (x1 - x0, y1 - y0))
            prob_accum[y0:y1, x0:x1] += resized
            count_accum[y0:y1, x0:x1] += 1.0

    prob_map = prob_accum / np.maximum(count_accum, 1e-6)
    return prob_map, (float(np.max(cls_scores)) if cls_scores else 0.0)
