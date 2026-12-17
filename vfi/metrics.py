"""Optional pretrained LPIPS-AlexNet metric, loaded once and kept out of model timings."""

import hashlib
import importlib.metadata
from pathlib import Path

import numpy as np

from .io import validate_pair

ALEXNET_URL = "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
ALEXNET_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
ALEXNET_FILE = "alexnet-owt-7be5be79.pth"
DEFAULT_CACHE = "weights/torch/hub"


class LPIPSMetric:
    def __init__(self, device="auto", cache=DEFAULT_CACHE):
        try:
            import torch
            import lpips
        except ImportError as exc:
            raise RuntimeError("LPIPS requires pip install -e '.[perceptual]' and `vfi setup-lpips`.") from exc
        self.torch = torch
        self.cache = Path(cache).resolve()
        checkpoint = self.cache / "checkpoints" / ALEXNET_FILE
        if not checkpoint.is_file():
            raise FileNotFoundError("LPIPS AlexNet weights missing. Run `vfi setup-lpips` first.")
        self.sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if self.sha256 != ALEXNET_SHA256:
            raise ValueError("LPIPS AlexNet checkpoint SHA-256 mismatch.")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("LPIPS supports cpu or cuda.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable for LPIPS.")
        # Use the verified local backbone; inference never triggers a network download.
        old_cache = torch.hub.get_dir()
        try:
            torch.hub.set_dir(str(self.cache))
            # pretrained=False postpones only the learned linear weights; the
            # AlexNet backbone remains pretrained because pnet_rand=False.
            self.network = lpips.LPIPS(net="alex", version="0.1", pretrained=False,
                                       pnet_rand=False, verbose=False)
        finally:
            torch.hub.set_dir(old_cache)
        linear = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
        state = torch.load(linear, map_location="cpu", weights_only=True)
        self.network.load_state_dict(state, strict=False)  # bundled keys contain only linear heads
        self.network.to(self.device).eval()
        self.linear_sha256 = hashlib.sha256(linear.read_bytes()).hexdigest()

    def __call__(self, reference, prediction):
        validate_pair(reference, prediction)
        torch = self.torch
        height, width = reference.shape[:2]
        tensors = []
        for frame in (reference, prediction):
            tensor = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1)))
            tensor = tensor.unsqueeze(0).to(self.device)
            tensor = torch.nn.functional.pad(tensor, (0, max(0, 64 - width),
                                                      0, max(0, 64 - height)), mode="replicate")
            tensors.append(tensor)
        with torch.inference_mode():
            value = float(self.network(*tensors, normalize=True).item())
        if not np.isfinite(value):
            raise ValueError("LPIPS produced a non-finite score.")
        return value

    def metadata(self):
        return {"metric": "LPIPS", "package_version": importlib.metadata.version("lpips"),
                "version": "0.1", "backbone": "ImageNet-pretrained AlexNet",
                "learned_linear_weights_sha256": self.linear_sha256,
                "backbone_sha256": self.sha256, "device": self.device,
                "input": "RGB float32 [0,1], normalize=True maps to [-1,1]",
                "padding": "replicate bottom/right to minimum 64x64; no resize",
                "direction": "lower is better"}
