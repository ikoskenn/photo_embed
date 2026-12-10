"""Whether the installed PyTorch can run on an NVIDIA GPU of a given age."""
from photo_embed.embedder import cuda_supported

NEW = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]   # like a CUDA 12.8+ build
OLD = ["sm_50", "sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90", "compute_90"]   # like cu126


def test_pascal_needs_an_older_build():
    assert not cuda_supported((6, 1), NEW)            # Quadro P2000, GTX 1080
    assert cuda_supported((6, 1), OLD)


def test_newer_gpus():
    assert cuda_supported((8, 9), NEW)                # an sm_86 build runs on 8.9 (same generation)
    assert cuda_supported((7, 5), NEW)
    assert cuda_supported((12, 0), NEW)
    assert cuda_supported((10, 3), ["sm_90", "compute_90"])   # PTX: compiled when loaded
    assert not cuda_supported((10, 3), ["sm_90"])
    assert cuda_supported((8, 6), [])                 # unknown: the trial run decides
