"""TumorNetX inference.

Loads the exported H5 checkpoints from Hugging Face, runs the exact
preprocessing pipeline, and averages the softmax outputs
(optional 2-seed ensemble + horizontal-flip TTA). Also computes Grad-CAM.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from model import CLASS_NAMES, IMAGE_SIZE, TumorNetX
from preprocess import load_image_bytes

WEIGHTS_REPO = "sifatlab/brain-tumor-afhnet-weights_TumorNetX"
SEED_FILES = (
    "PROPOSED_H5_Proposed_seed42_fp16.pt",
    "PROPOSED_H5_Proposed_seed43_fp16.pt",
)


def _torch_load(path: str | Path):
    """Load a state_dict safely across PyTorch versions."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        # Trusted checkpoint from our own Hugging Face repo.
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model(path: str | Path, device: torch.device) -> TumorNetX:
    """Build TumorNetX and load one checkpoint."""
    model = TumorNetX()
    state = _torch_load(path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match TumorNetX. "
            f"Missing keys: {missing[:5]} ... Unexpected keys: {unexpected[:5]} ..."
        )
    model.to(device)
    model.eval()
    return model


def _norm(m: np.ndarray) -> np.ndarray:
    return (m - m.min()) / (m.max() - m.min() + 1e-8)


class TumorNetXPredictor:
    """Holds one or two models and predicts class probabilities."""

    def __init__(
        self,
        use_ensemble: bool = False,
        device: str | None = None,
        weight_paths: list[str | Path] | None = None,
        tta: bool = True,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tta = bool(tta)
        self.class_names = CLASS_NAMES
        self.use_ensemble = bool(use_ensemble)

        if weight_paths is not None:
            paths = [str(p) for p in weight_paths]
        else:
            names = SEED_FILES if use_ensemble else SEED_FILES[:1]
            paths = []
            for name in names:
                local = Path(name)
                if local.exists():
                    paths.append(str(local))
                else:
                    paths.append(hf_hub_download(repo_id=WEIGHTS_REPO, filename=name))
        if not paths:
            raise ValueError("No checkpoint files were provided.")

        self.model_paths = paths
        self.models = [load_model(p, self.device) for p in paths]

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(img))
        return x.permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, image_bytes: bytes) -> np.ndarray:
        """Return a length-4 numpy array of class probabilities."""
        x = self._to_tensor(load_image_bytes(image_bytes))
        probs = []
        for model in self.models:
            p = F.softmax(model(x).float(), dim=1)
            if self.tta:
                p = (p + F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)) / 2.0
            probs.append(p)
        return torch.stack(probs, dim=0).mean(dim=0)[0].cpu().numpy()

    def gradcam(self, image_bytes: bytes, target: int | None = None):
        """Grad-CAM with the first loaded model (Section 31 of the notebook).

        Returns (preprocessed_gray, cnn_map, vit_map, fused_map); maps are 320x320 in [0, 1].
        """
        img = load_image_bytes(image_bytes)
        x = self._to_tensor(img)
        model = self.models[0]
        model.eval()
        model.cam_mode = True
        try:
            with torch.enable_grad():
                logits = model(x).float()
                cls = int(logits.argmax(1)) if target is None else int(target)
                model.zero_grad(set_to_none=True)
                logits[0, cls].backward()
            fm, tok = model._cam
            cam_c = F.relu((fm.grad.mean((2, 3), keepdim=True) * fm).sum(1))[0]
            s = int(round(math.sqrt(tok.size(1))))
            cam_v = F.relu((tok.grad.mean(1, keepdim=True) * tok).sum(2))[0].reshape(s, s)
        finally:
            model.cam_mode = False
            model._cam = None
            model.zero_grad(set_to_none=True)

        def up(m: torch.Tensor) -> np.ndarray:
            return cv2.resize(m.detach().cpu().numpy().astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE),
                              interpolation=cv2.INTER_CUBIC)

        cc, cv_ = _norm(up(cam_c)), _norm(up(cam_v))
        return img[..., 0], cc, cv_, _norm(cc + cv_)

    @property
    def device_name(self) -> str:
        return str(self.device)
