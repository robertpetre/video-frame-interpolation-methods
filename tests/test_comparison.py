import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from vfi.comparison import (cleanup_comparison, generate_comparison, select_frame,
                            selected_frame_quality)
from vfi.evaluate import quality
from vfi.methods import Blending, OpticalFlow
from vfi.video import encode_video, read_video


class DistinctMidpoint(Blending):
    """Test double makes generated frames distinguishable from every original."""
    name = "rife"

    def interpolate(self, frame0, frame1):
        return np.full_like(frame0, [0.8, 0.2, 0.1])


def source_video(tmp_path):
    source = tmp_path / "source.mp4"
    frames = [np.full((32, 48, 3), value, np.float32) for value in (0.1, 0.4, 0.9)]
    frames[1][..., 0] = np.linspace(0, 1, 48)
    encode_video(frames, source, 3)
    return source


def test_common_index_types_alignment_zoom_and_exports(tmp_path):
    source = source_video(tmp_path)
    originals, _ = read_video(source)
    state = generate_comparison(source, [Blending(), OpticalFlow(), DistinctMidpoint()])
    folder = Path(state["folder"])
    try:
        assert state["input_frames"] == 3 and state["output_frames"] == 6
        assert state["output_fps"] == 6
        for name in ("blending", "flow", "rife"):
            assert len(state["frame_paths"][name]) == 6
            decoded, fps = read_video(state["videos"][name])
            assert len(decoded) == 6 and fps == 6
        _, description, pictures = select_frame(state, 2)
        assert "ORIGINAL" in description and "0.333 s" in description
        for picture in pictures:
            np.testing.assert_array_equal(picture, originals[1])
        _, description, middle = select_frame(state, 1)
        assert "GENERATED" in description
        np.testing.assert_array_equal(middle[2][0, 0], [204, 51, 26])
        assert not np.array_equal(middle[0], middle[2])
        _, _, enlarged = select_frame(state, 2, zoom=2)
        expected = cv2.resize(originals[1][8:24, 12:36], (48, 32),
                              interpolation=cv2.INTER_NEAREST)
        for picture in enlarged:
            np.testing.assert_array_equal(picture, expected)
        index, description, last = select_frame(state, 100)
        assert index == 5 and "REPEATED ORIGINAL" in description
        for picture in last:
            np.testing.assert_array_equal(picture, originals[-1])
        assert select_frame(state, -10)[0] == 0
        assert json.loads((folder / "comparison.json").read_text())["output_frames"] == 6
        with pytest.raises(ValueError, match="Zoom"):
            select_frame(state, 1, zoom=10)
    finally:
        cleanup_comparison(state)
    assert not folder.exists()
    cleanup_comparison(state)


@pytest.mark.parametrize("stride", [2, 4])
def test_reference_midpoints_alignment_scores_and_zoom_independence(tmp_path, stride):
    source = tmp_path / "reference.mp4"
    encode_video([np.full((32, 48, 3), value, np.float32)
                  for value in (0.1, 0.2, 0.35, 0.4, 0.8, 0.9, 0.7, 0.6, 0.3)], source, 6)
    decoded, _ = read_video(source)

    class SpyBlending(Blending):
        def __init__(self):
            self.inputs = []

        def interpolate(self, first, last):
            self.inputs.append((first.copy(), last.copy()))
            return super().interpolate(first, last)

    spy = SpyBlending()
    state = generate_comparison(source, [spy, OpticalFlow(), DistinctMidpoint()],
                                reference_stride=stride)
    try:
        assert state["input_fps"] == 6 / stride
        assert state["output_fps"] == 12 / stride
        reference, rows, explanation = selected_frame_quality(state, 1)
        expected_index = stride // 2
        np.testing.assert_array_equal(reference, decoded[expected_index])
        assert f"withheld source frame {expected_index}" in explanation
        first, last = (decoded[i].astype(np.float32) / 255 for i in (0, stride))
        expected = quality(decoded[expected_index].astype(np.float32) / 255, (first + last) * 0.5)
        assert rows[0] == ["blending", f"{expected['psnr_db']:.2f}", f"{expected['ssim']:.4f}"]
        # The reference is withheld: every model input is from the retained source sequence.
        retained = [f.astype(np.float32) / 255 for f in decoded[::stride]]
        for first_input, last_input in spy.inputs:
            assert any(np.array_equal(first_input, frame) for frame in retained)
            assert any(np.array_equal(last_input, frame) for frame in retained)
        select_frame(state, 1, zoom=3)
        assert selected_frame_quality(state, 1)[1] == rows
        assert "identical" in selected_frame_quality(state, 0)[1][0][1]
        assert "Copied original" in selected_frame_quality(state, 0)[2]
        assert selected_frame_quality(state, state["output_frames"] - 1)[0] is None
        assert selected_frame_quality(state, state["output_frames"] - 1)[1][0][1] == "N/A"
        record = json.loads((Path(state["folder"]) / "comparison.json").read_text())
        assert record["frame_quality"]["blending"][0]["psnr_db"] == "Infinity"
    finally:
        cleanup_comparison(state)


def test_metrics_are_unavailable_without_reference_and_short_sources_are_rejected(tmp_path):
    source = source_video(tmp_path)
    state = generate_comparison(source, [Blending(), OpticalFlow(), DistinctMidpoint()])
    try:
        reference, rows, explanation = selected_frame_quality(state, 1)
        assert reference is None and all(row[1:] == ["N/A", "N/A"] for row in rows)
        assert "No reference" in explanation
        assert selected_frame_quality(None, 1)[1] == []
    finally:
        cleanup_comparison(state)
    with pytest.raises(ValueError, match="too short"):
        generate_comparison(source, [Blending(), OpticalFlow(), DistinctMidpoint()], reference_stride=4)
    with pytest.raises(ValueError, match="Reference mode"):
        generate_comparison(source, [Blending(), OpticalFlow(), DistinctMidpoint()], reference_stride=3)


def test_failed_generation_cleans_cache_and_missing_state_is_explicit(tmp_path, monkeypatch):
    source = source_video(tmp_path)
    folders = []
    original_mkdtemp = tempfile.mkdtemp

    def temporary_folder(prefix):
        folder = original_mkdtemp(prefix=prefix, dir=tmp_path)
        folders.append(Path(folder))
        return folder

    class BrokenRIFE(DistinctMidpoint):
        def interpolate(self, *args):
            raise RuntimeError("failed inference")

    monkeypatch.setattr("vfi.comparison.tempfile.mkdtemp", temporary_folder)
    with pytest.raises(RuntimeError, match="failed inference"):
        generate_comparison(source, [Blending(), OpticalFlow(), BrokenRIFE()])
    assert folders and all(not folder.exists() for folder in folders)
    with pytest.raises(ValueError, match="Generate"):
        select_frame(None, 1)
