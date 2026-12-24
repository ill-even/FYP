"""RegionalStyleNet -- the model class trained by
notebooks/02_regional_style_trainer_v3.ipynb (section B3).

Keep this file IDENTICAL to the notebook's %%writefile regional_style_net.py
cell: the exported state_dict only loads into the same layer layout. The copy
the notebook exports next to the weights is never imported from the data
folder (that would execute code from data/, the same risk the JSON config
avoids) -- this vendored copy is what regional_style.py uses.
"""
import torch.nn as nn
from torchvision import models


class RegionalStyleNet(nn.Module):
    def __init__(self, n_classes, embed_dim=128, unfreeze_last=3, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.mobilenet_v3_small(weights=weights)
        self.features = base.features
        self.pool = base.avgpool
        feat_dim = base.classifier[0].in_features          # 576 after global pooling
        self.embed = nn.Sequential(nn.Flatten(), nn.Linear(feat_dim, embed_dim), nn.Hardswish())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim, n_classes))

        for p in self.features.parameters():
            p.requires_grad = False
        if unfreeze_last > 0:                               # (list[-0:] would be the whole list, hence the guard)
            for block in list(self.features)[-unfreeze_last:]:
                for p in block.parameters():
                    p.requires_grad = True

    def embedding(self, x):
        return self.embed(self.pool(self.features(x)))      # L2-normalise before comparing

    def forward(self, x):
        return self.head(self.embedding(x))
