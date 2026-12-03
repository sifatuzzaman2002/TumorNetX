"""TumorNetX model definition.

Architecture: ConvNeXt-T (CNN) + BEiT-B/16 (ViT) -> concat fusion -> classifier.

This is the H5 "proposed" network from the training notebook
(fusion = concat, multilevel = False). The state_dict keys match the exported
checkpoints exactly:

  cnn.net.*, cnn.mean, cnn.std
  vit.net.*, vit.mean, vit.std
  groups.nc.0.*, groups.nv.0.*
  fusion.mlp.1.*
  classifier.1.*

The normal forward pass is unchanged. `cam_mode` is only switched on by
inference.py to compute Grad-CAM (same method as Section 31 of the notebook).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import timm

CNN_TIMM = "convnext_tiny"
VIT_TIMM = "beit_base_patch16_224"
IMAGE_SIZE = 320
NUM_CLASSES = 4
EMB = 512
DROP = 0.3
CLASS_NAMES = ("Glioma", "Meningioma", "No Tumor", "Pituitary")


class CNNBranch(nn.Module):
    """ConvNeXt-T feature extractor -> 768-d global vector."""

    def __init__(self) -> None:
        super().__init__()
        self.net = timm.create_model(CNN_TIMM, pretrained=False, num_classes=0)
        cfg = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1))
        self.dim = int(self.net.num_features)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.forward_features((x - self.mean) / self.std)

    def pool(self, fm: torch.Tensor) -> torch.Tensor:
        return self.net.forward_head(fm, pre_logits=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x))


class ViTBranch(nn.Module):
    """BEiT-B/16 feature extractor -> 768-d global vector."""

    def __init__(self) -> None:
        super().__init__()
        self.net = timm.create_model(VIT_TIMM, pretrained=False, num_classes=0, img_size=IMAGE_SIZE)
        cfg = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1))
        self.dim = int(self.net.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.net.forward_features((x - self.mean) / self.std)
        return self.net.forward_head(tokens, pre_logits=True)

    # ---- used only for Grad-CAM ----
    def spatial_tokens(self, x: torch.Tensor) -> torch.Tensor:
        t = self.net.forward_features((x - self.mean) / self.std)
        return t[:, int(getattr(self.net, "num_prefix_tokens", 1)):]

    def pool(self, tok: torch.Tensor) -> torch.Tensor:
        g = tok.mean(1)
        fn = getattr(self.net, "fc_norm", None)
        return fn(g) if fn is not None else g


class BranchGroups(nn.Module):
    """LayerNorm each branch vector, then concatenate."""

    def __init__(self, dims_c: list[int], dims_v: list[int]) -> None:
        super().__init__()
        self.nc = nn.ModuleList([nn.LayerNorm(d) for d in dims_c])
        self.nv = nn.ModuleList([nn.LayerNorm(d) for d in dims_v])
        self.Dc = sum(dims_c)
        self.Dv = sum(dims_v)

    def forward(self, feats_c: list[torch.Tensor], feats_v: list[torch.Tensor]):
        c = torch.cat([n(f) for n, f in zip(self.nc, feats_c)], dim=1)
        v = torch.cat([n(f) for n, f in zip(self.nv, feats_v)], dim=1)
        return c, v


class ConcatFusion(nn.Module):
    """H0/H5 concat head: [CNN ; ViT] -> MLP."""

    def __init__(self, Dc: int, Dv: int, emb: int = EMB, drop: float = DROP) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(Dc + Dv, emb),
            nn.GELU(),
            nn.Dropout(drop),
        )

    def forward(self, c: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([c, v], dim=1))


class TumorNetX(nn.Module):
    """Hybrid CNN + ViT classifier used by the web demo."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn = CNNBranch()
        self.vit = ViTBranch()
        self.groups = BranchGroups([self.cnn.dim], [self.vit.dim])
        self.fusion = ConcatFusion(self.groups.Dc, self.groups.Dv)
        self.classifier = nn.Sequential(
            nn.Dropout(DROP / 2),
            nn.Linear(EMB, NUM_CLASSES),
        )
        self.last_emb: torch.Tensor | None = None
        self.cam_mode = False
        self._cam = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cam_mode:
            # Grad-CAM: backbones frozen; their feature maps become leaves and the
            # pooled vectors are rebuilt from them so gradients can reach the maps.
            with torch.no_grad():
                fm = self.cnn.features(x)
                tok = self.vit.spatial_tokens(x)
            fm = fm.detach().float().requires_grad_(True)
            tok = tok.detach().float().requires_grad_(True)
            self._cam = (fm, tok)
            gc, gv = self.cnn.pool(fm), self.vit.pool(tok)
        else:
            gc = self.cnn(x)
            gv = self.vit(x)
        c, v = self.groups([gc], [gv])
        emb = self.fusion(c, v)
        self.last_emb = emb.detach()
        return self.classifier(emb)
