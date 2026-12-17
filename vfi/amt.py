"""Inference adapter for the authors' pretrained AMT-S (fixed midpoint)."""

import hashlib
import importlib
import subprocess
import sys
import typing
from pathlib import Path

import numpy as np

from .io import validate_pair

AMT_URL = "https://github.com/MCG-NKU/AMT"
AMT_COMMIT = "70f988fbfc0d3d458beba1ee49caf876e57968fe"
AMT_WEIGHTS_URL = "https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth"
AMT_SHA256 = "07e7e03405c213fe4405678db9b42d05671e48c56faf6a441b99bb0047d3cf77"


class AMT:
    name = "amt"

    def __init__(self, repo="external/AMT", weights="weights/amt/amt-s.pth", device="auto"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("AMT requires PyTorch: pip install -e '.[amt]'.") from exc
        self.torch = torch
        self.repo, self.weights = Path(repo).resolve(), Path(weights).resolve()
        if not (self.repo / "networks/AMT-S.py").is_file() or not self.weights.is_file():
            raise FileNotFoundError("AMT-S source/checkpoint missing. Run `vfi setup-amt` first.")
        self.sha256 = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        if self.sha256 != AMT_SHA256:
            raise ValueError("AMT-S checkpoint SHA-256 mismatch; run `vfi setup-amt`.")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("AMT supports cpu or cuda.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Use --device cpu.")
        loaded = sys.modules.get("networks")
        if loaded is not None and not any(
            Path(p).resolve() == self.repo / "networks" for p in getattr(loaded, "__path__", [])
        ):
            raise RuntimeError("Another `networks` package is loaded; use a fresh process for AMT.")
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        model = importlib.import_module("networks.AMT-S").Model
        # Official checkpoint uses typing.OrderedDict; do not enable arbitrary pickle loading.
        with torch.serialization.safe_globals([typing.OrderedDict]):
            state = torch.load(self.weights, map_location="cpu", weights_only=True)
        self.network = model(corr_radius=3, corr_lvls=4, num_flows=3)
        self.network.load_state_dict(state["state_dict"], strict=True)
        self.network.to(self.device).eval()

    def interpolate(self, frame0, frame1):
        validate_pair(frame0, frame1)
        torch = self.torch
        height, width = frame0.shape[:2]
        # Official symmetric replicate padding. Minimum 128 keeps the last
        # correlation pyramid level at least 2x2 (grid_sample divides by size-1).
        ph = max(128, (height + 15) // 16 * 16) - height
        pw = max(128, (width + 15) // 16 * 16) - width
        padding = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        tensors = [torch.nn.functional.pad(
            torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1)))
            .unsqueeze(0).to(self.device), padding, mode="replicate") for frame in (frame0, frame1)]
        with torch.inference_mode():
            midpoint = torch.full((1, 1, 1, 1), 0.5, device=self.device)
            output = self.network(*tensors, midpoint, scale_factor=1.0, eval=True)["imgt_pred"]
        output = output[0, :, ph // 2:ph // 2 + height, pw // 2:pw // 2 + width]
        result = np.ascontiguousarray(output.cpu().numpy().transpose(1, 2, 0), dtype=np.float32)
        validate_pair(frame0, result)
        return result

    def synchronize(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def metadata(self):
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repo, text=True)
        return {"name": self.name, "model": "AMT-S", "device": self.device,
                "source": AMT_URL, "source_commit": actual.strip(),
                "checkpoint_source": AMT_WEIGHTS_URL, "checkpoint": str(self.weights),
                "checkpoint_sha256": self.sha256, "precision": "float32",
                "input_conversion": "RGB [0,1]", "scale_factor": 1.0, "timestep": 0.5,
                "padding": "symmetric replicate; multiple of 16, minimum 128x128", "tta": False}
