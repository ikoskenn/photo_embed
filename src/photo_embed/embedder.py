"""SigLIP 2 image/text embeddings via open_clip."""

from __future__ import annotations

import os
import threading

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .config import DEFAULT_MODEL, DEFAULT_PRETRAINED  # noqa: E402


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED,
                 device: str | None = None):
        self.device = device or pick_device()
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        # fp16 on GPU/MPS: ~20% faster, embeddings match fp32 to cos > 0.9999.
        self.dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.model = model.to(self.device, self.dtype).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.key = f"{model_name}/{pretrained}"
        # The server encodes queries while the indexer embeds images: one model call at a time.
        self._lock = threading.Lock()

    def calibration(self) -> tuple[float, float] | None:
        """(scale, bias) turning a cosine similarity into a probability, sigmoid(cos * scale + bias),
        for models trained that way (SigLIP); None for others (CLIP)."""
        bias = getattr(self.model, "logit_bias", None)
        if bias is None:
            return None
        return float(self.model.logit_scale.detach().exp()), float(bias.detach())

    @torch.inference_mode()
    def embed_tensors(self, tensors: list) -> np.ndarray:
        batch = torch.stack(tensors).to(self.device, self.dtype)
        with self._lock:
            feats = self.model.encode_image(batch)
        return F.normalize(feats.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        with self._lock:
            feats = self.model.encode_text(tokens)
        return F.normalize(feats.float(), dim=-1).cpu().numpy()
