"""One RGB interface for a trivial, classical, and learned interpolator."""

import hashlib
import importlib
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .io import validate_pair

RIFE_COMMIT = "5d8adbdd40e12c2c8f91930eff838aebe561c086"
RIFE_URL = "https://github.com/hzwer/ECCV2022-RIFE"
RIFE_WEIGHTS_URL = "https://drive.google.com/file/d/1h42aGYPNJn2q8j_GVkS_yDu__G_UZ2GX/view"
RIFE_SHA256 = "2b48d6f7c7c09c109ad50372e9d9dc722a75859dc20e8832a62826ecede35ad3"
METHOD_NAMES = ("blending", "flow", "rife", "amt")


class Blending:
    name = "blending"
    device = "cpu"

    def interpolate(self, frame0, frame1):
        validate_pair(frame0, frame1)
        return (frame0 + frame1) * np.float32(0.5)

    def synchronize(self):
        pass

    def metadata(self):
        return {"name": self.name, "device": self.device, "alpha": 0.5}


def forward_splat(frame, flow):
    """Accumulate each source pixel at x + flow with bilinear weights.

    Returns unnormalized RGB sums and coverage. Unlike backward remapping,
    this uses vectors on the grid on which they were estimated.
    """
    height, width = frame.shape[:2]
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    x, y = xx + flow[..., 0], yy + flow[..., 1]
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    dx, dy = x - x0, y - y0
    colors = np.zeros((height * width, 3), np.float32)
    weights = np.zeros(height * width, np.float32)
    for ox, oy, weight in (
        (0, 0, (1 - dx) * (1 - dy)),
        (1, 0, dx * (1 - dy)),
        (0, 1, (1 - dx) * dy),
        (1, 1, dx * dy),
    ):
        xi, yi = x0 + ox, y0 + oy
        valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        index = (yi[valid] * width + xi[valid]).ravel()
        w = weight[valid].astype(np.float32)
        np.add.at(weights, index, w)
        np.add.at(colors, index, frame[valid] * w[:, None])
    return colors.reshape(height, width, 3), weights.reshape(height, width)


class OpticalFlow(Blending):
    name = "flow"
    parameters = dict(pyr_scale=0.5, levels=4, winsize=25, iterations=5,
                      poly_n=7, poly_sigma=1.5, flags=0)

    def interpolate(self, frame0, frame1):
        validate_pair(frame0, frame1)
        if np.array_equal(frame0, frame1):
            return frame0.copy()
        # Farneback expects conventional 0..255 intensity scale.
        gray0 = cv2.cvtColor(frame0, cv2.COLOR_RGB2GRAY) * 255
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY) * 255
        flow01 = cv2.calcOpticalFlowFarneback(gray0, gray1, None, **self.parameters)
        flow10 = cv2.calcOpticalFlowFarneback(gray1, gray0, None, **self.parameters)
        sum0, weight0 = forward_splat(frame0, flow01 * 0.5)
        sum1, weight1 = forward_splat(frame1, flow10 * 0.5)
        weight = weight0 + weight1
        result = (frame0 + frame1) * 0.5
        covered = weight > 1e-6
        result[covered] = (sum0[covered] + sum1[covered]) / weight[covered, None]
        return np.clip(result, 0, 1).astype(np.float32)

    def metadata(self):
        return {"name": self.name, "device": self.device, "parameters": self.parameters,
                "warping": "bidirectional half-flow bilinear forward splatting",
                "holes": "blending", "occlusion_model": "none"}


class RIFE:
    """Paper IFNet weights, not the separate HD / Practical-RIFE architectures.

    Only the upstream inference network is imported; training losses and the
    optimizer are unnecessary. The original pipeline uses OpenCV BGR inputs.
    """
    name = "rife"

    def __init__(self, repo="external/RIFE", weights="weights/rife/flownet.pkl", device="auto"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("RIFE requires PyTorch: pip install -e '.[rife]'.") from exc
        self.torch = torch
        repo, weights = Path(repo).resolve(), Path(weights).resolve()
        if not (repo / "model/IFNet.py").is_file() or not weights.is_file():
            raise FileNotFoundError(
                "RIFE source/checkpoint missing. Run `vfi setup-rife` first. "
                "Use the paper RIFE checkpoint, not RIFE_m or HD weights."
            )
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("RIFE supports cpu or cuda; MPS is not enabled for this upstream model.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Use --device cpu or a GPU Colab runtime.")
        # Upstream uses absolute `model.*` imports. Refuse a different loaded model package.
        loaded = sys.modules.get("model")
        if loaded is not None and not any(
            Path(p).resolve() == repo / "model" for p in getattr(loaded, "__path__", [])
        ):
            raise RuntimeError("Another `model` package is already loaded; run RIFE in a fresh process.")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        module = importlib.import_module("model.IFNet")
        warplayer = importlib.import_module("model.warplayer")
        # Upstream creates warp grids on a global device. Honor explicit CPU too.
        warplayer.device = torch.device(self.device)
        warplayer.backwarp_tenGrid.clear()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.network = module.IFNet().to(self.device).eval()
        self.network.load_state_dict(state, strict=True)
        self.repo, self.weights = repo, weights
        self.sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()

    def interpolate(self, frame0, frame1):
        validate_pair(frame0, frame1)
        torch = self.torch
        height, width = frame0.shape[:2]
        tensors = []
        for frame in (frame0, frame1):
            bgr = np.ascontiguousarray(frame[..., ::-1].transpose(2, 0, 1))
            tensor = torch.from_numpy(bgr).unsqueeze(0).to(self.device)
            tensors.append(torch.nn.functional.pad(tensor, (0, -width % 32, 0, -height % 32)))
        with torch.inference_mode():
            output = self.network(torch.cat(tensors, dim=1), scale=[4, 2, 1], timestep=0.5)[2][2]
        bgr = output[0, :, :height, :width].cpu().numpy().transpose(1, 2, 0)
        return np.ascontiguousarray(np.clip(bgr[..., ::-1], 0, 1), dtype=np.float32)

    def synchronize(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def metadata(self):
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo,
                                capture_output=True, text=True)
        return {"name": self.name, "device": self.device, "precision": "float32",
                "source": RIFE_URL, "source_commit": result.stdout.strip() or "unknown",
                "checkpoint": str(self.weights), "checkpoint_sha256": self.sha256,
                "checkpoint_source": RIFE_WEIGHTS_URL, "model": "paper IFNet",
                "input_conversion": "RGB -> BGR -> IFNet -> RGB", "tta": False,
                "scale": [4, 2, 1], "padding": "zero, bottom/right to multiple of 32"}


def make_method(name, **kwargs):
    if name == "blending":
        return Blending()
    if name == "flow":
        return OpticalFlow()
    if name == "rife":
        return RIFE(**{key: value for key, value in kwargs.items()
                       if key in {"repo", "weights", "device"}})
    if name == "amt":
        from .amt import AMT
        return AMT(repo=kwargs.get("amt_repo", "external/AMT"),
                   weights=kwargs.get("amt_weights", "weights/amt/amt-s.pth"),
                   device=kwargs.get("device", "auto"))
    raise ValueError(f"Unknown method: {name}")
