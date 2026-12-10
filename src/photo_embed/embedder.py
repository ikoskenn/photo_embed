"""SigLIP 2 image/text embeddings via open_clip."""

from __future__ import annotations

import os
import threading

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from . import timing  # noqa: E402
from .config import DEFAULT_MODEL, DEFAULT_PRETRAINED  # noqa: E402


def _arch_number(arch: str) -> int | None:
    digits = "".join(c for c in arch.split("_", 1)[-1] if c.isdigit())
    return int(digits) if digits else None


def cuda_supported(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """Whether a PyTorch build made for `arch_list` (torch.cuda.get_arch_list()) has code for a GPU of
    this compute capability: compiled for it, or for an older one of the same generation, or PTX of
    an older one (compiled when loaded)."""
    if not arch_list:
        return True                      # unknown: let the trial run decide
    major, minor = capability
    have = major * 10 + minor
    for arch in arch_list:
        n = _arch_number(arch)
        if n is None:
            continue
        if arch.startswith("compute_") and n <= have:
            return True
        if arch.startswith("sm_") and n // 10 == major and n <= have:
            return True
    return False


def cuda_problem() -> str | None:
    """Why the NVIDIA GPU can't be used with this PyTorch, or None if it works. Newer PyTorch CUDA
    builds leave out older GPUs (e.g. Pascal, Quadro P2000 / GTX 10x0, in CUDA 12.8 and later)."""
    try:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        if not cuda_supported(cap, torch.cuda.get_arch_list()):
            return (f"{name} (CUDA capability {cap[0]}.{cap[1]}) is too old for this PyTorch build "
                    f"(CUDA {torch.version.cuda}); reinstalling with PHOTO_EMBED_TORCH=cu126 lets it use the GPU")
        torch.ones(8, device="cuda", dtype=torch.float16).mul_(2).sum().item()   # a trial run
        return None
    except Exception as e:  # pragma: no cover - depends on the GPU
        return f"the GPU doesn't work with this PyTorch: {str(e).strip().splitlines()[0]}"


DEVICE_NOTE: str | None = None   # why a GPU that is there isn't used (shown in the status panel)


def pick_device() -> str:
    global DEVICE_NOTE
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        problem = cuda_problem()
        if problem is None:
            return "cuda"
        DEVICE_NOTE = f"Using the CPU (slower): {problem}"
        print(DEVICE_NOTE, flush=True)
    return "cpu"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED,
                 device: str | None = None):
        self.device = device or pick_device()
        self.device_note = None if device else DEVICE_NOTE   # why a GPU there isn't used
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
        with timing.span("text model"):
            tokens = self.tokenizer(texts).to(self.device)
            with self._lock:   # also waits while the indexer is using the model
                feats = self.model.encode_text(tokens)
            return F.normalize(feats.float(), dim=-1).cpu().numpy()
