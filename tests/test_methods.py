from pathlib import Path

import cv2
import numpy as np
import pytest

from vfi.evaluate import quality
from vfi.io import read_image, write_image, write_json
from vfi.methods import Blending, OpticalFlow, RIFE, forward_splat


@pytest.mark.parametrize("method", [Blending(), OpticalFlow()])
def test_identical_frames_are_preserved(method):
    frame = np.random.default_rng(4).random((64, 80, 3), dtype=np.float32)
    result = method.interpolate(frame, frame)
    assert np.max(np.abs(result - frame)) < 1e-5
    scores = quality(frame, frame)
    assert scores["psnr_db"] == float("inf")
    assert scores["ssim"] == pytest.approx(1)


def test_splat_moves_pixels_forward_and_tracks_coverage():
    frame = np.zeros((16, 24, 3), np.float32)
    frame[8, 5] = [1, 0, 0]
    flow = np.zeros((16, 24, 2), np.float32)
    flow[..., 0] = 2.5
    colors, weights = forward_splat(frame, flow)
    assert colors[8, 7, 0] == pytest.approx(0.5)
    assert colors[8, 8, 0] == pytest.approx(0.5)
    assert weights[:, 0].sum() == 0


def test_optical_flow_reconstructs_known_translation_better_than_blending():
    rng = np.random.default_rng(12)
    first = cv2.GaussianBlur(rng.random((96, 128, 3), dtype=np.float32), (5, 5), 0) * 0.8
    # Add a textured object to make the displacement measurable.
    first[25:70, 25:60, 0] += 0.2
    def shifted(pixels):
        return cv2.warpAffine(first, np.float32([[1, 0, pixels], [0, 1, 0]]), (128, 96),
                              borderMode=cv2.BORDER_REFLECT101)
    last, reference = shifted(8), shifted(4)
    flow = OpticalFlow().interpolate(first, last)
    blend = Blending().interpolate(first, last)
    region = np.s_[16:-16, 16:-16]
    assert np.mean((flow[region] - reference[region]) ** 2) < np.mean(
        (blend[region] - reference[region]) ** 2) * 0.5


def test_input_contract_and_rgb_io(tmp_path):
    red = np.zeros((16, 24, 3), np.float32)
    red[..., 0] = 1
    write_image(tmp_path / "red.png", red)
    np.testing.assert_array_equal(read_image(tmp_path / "red.png"), red)
    with pytest.raises(ValueError, match="float32"):
        Blending().interpolate(red.astype(np.float64), red)
    with pytest.raises(ValueError, match="same shape"):
        Blending().interpolate(red, red[:8])
    with pytest.raises(ValueError, match="finite"):
        Blending().interpolate(red * np.nan, red)
    write_json(tmp_path / "infinity.json", {"psnr": float("inf")})
    assert '"Infinity"' in (tmp_path / "infinity.json").read_text()


def test_rife_missing_checkpoint_is_explicit(tmp_path):
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError, match="setup-rife"):
        RIFE(repo=tmp_path, weights=tmp_path / "missing.pkl")


@pytest.mark.skipif(not Path("weights/rife/flownet.pkl").is_file(),
                    reason="Official checkpoint not downloaded; run vfi setup-rife")
def test_real_rife_preserves_shape_and_red_channel():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    model = RIFE(device="cpu")
    frame = np.zeros((37, 61, 3), np.float32)
    frame[..., 0] = 0.8
    result = model.interpolate(frame, frame)
    assert result.shape == frame.shape
    assert result.dtype == np.float32 and np.isfinite(result).all()
    assert 0 <= result.min() <= result.max() <= 1
    assert result[8:-8, 8:-8, 0].mean() > result[8:-8, 8:-8, 2].mean() + 0.5
