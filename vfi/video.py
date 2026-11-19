"""Bounded video processing and H.264 export, with explicit CFR handling."""

import shutil
import subprocess
import tempfile
import time
from itertools import chain
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .data import synthetic_frame
from .io import to_uint8, write_json


def ffmpeg_executable():
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def encode_video(frames, output, fps):
    iterator = iter(frames)
    try:
        first = next(iterator)
    except StopIteration as exc:
        raise ValueError("Cannot encode an empty video.") from exc
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = first.shape[:2]
    # H.264/yuv420p needs even dimensions. Edge padding avoids stretching content.
    command = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(output)]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame in chain([first], iterator):
                if frame.shape[:2] != (height, width):
                    raise ValueError("All encoded frames must have identical dimensions.")
                process.stdin.write(to_uint8(frame).tobytes())
            process.stdin.close()
            code = process.wait()
        except BaseException:
            process.stdin.close()
            process.kill()
            process.wait()
            raise
        if code:
            errors.seek(0)
            raise RuntimeError(f"FFmpeg export failed: {errors.read().decode(errors='replace')}")
    return output


def read_video(path, max_seconds=5, max_height=480):
    if max_seconds <= 0 or max_height < 8:
        raise ValueError("Video limits must be positive (height >= 8).")
    capture = cv2.VideoCapture(str(path))
    frames, timestamps = [], []
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open video.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0 or fps > 240:
            raise ValueError("Expected a valid video frame rate between 0 and 240 FPS.")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count / fps > max_seconds + 1 / fps:
            raise ValueError(f"Video exceeds {max_seconds} seconds; trim it first.")
        for index in range(int(max_seconds * fps) + 2):
            ok, bgr = capture.read()
            if not ok:
                break
            if index >= int(max_seconds * fps) + 1:
                raise ValueError(f"Video exceeds {max_seconds} seconds.")
            height, width = bgr.shape[:2]
            # Bound both dimensions (portrait videos included), at most 480×854 by default.
            scale = min(1.0, max_height / min(height, width),
                        (max_height * 16 / 9) / max(height, width))
            if scale < 1:
                bgr = cv2.resize(bgr, (max(8, round(width * scale)), max(8, round(height * scale))),
                                 interpolation=cv2.INTER_AREA)
            # Keep decoded frames in uint8; convert only the current pair for inference.
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if sum(frame.nbytes for frame in frames) > 256 * 1024 * 1024:
                raise ValueError("Decoded video exceeds demo memory budget; shorten or downscale it.")
            timestamps.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        if len(frames) < 2:
            raise ValueError("Video must contain at least two readable frames.")
        if len({frame.shape for frame in frames}) != 1:
            raise ValueError("Variable frame dimensions are not supported.")
        deltas = np.diff(timestamps)
        if np.any(deltas <= 0) or not np.allclose(deltas, 1 / fps, rtol=0.08, atol=0.002):
            raise ValueError("Video has variable or unavailable timestamps. Convert to CFR first "
                             "using the FFmpeg command documented in README.md.")
        return frames, fps
    finally:
        capture.release()


def process_video(input_path, method, output="outputs/interpolated.mp4", max_seconds=5,
                  max_height=480):
    input_path, output = Path(input_path).resolve(), Path(output).resolve()
    if input_path == output:
        raise ValueError("Input and output video paths must differ.")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must have .mp4 extension.")
    start = time.perf_counter()
    frames, fps = read_video(input_path, max_seconds, max_height)
    latencies = []
    first = frames[0].astype(np.float32) / 255
    second = frames[1].astype(np.float32) / 255
    method.interpolate(first, second)  # warmup, not part of inference latency

    def interpolated_frames():
        current = first
        for next_frame in frames[1:]:
            following = next_frame.astype(np.float32) / 255
            yield current
            method.synchronize()
            tick = time.perf_counter()
            middle = method.interpolate(current, following)
            method.synchronize()
            latencies.append(time.perf_counter() - tick)
            yield middle
            current = following
        yield current
        yield current

    encode_video(interpolated_frames(), output, 2 * fps)
    metadata = {"input": str(input_path), "output": str(output), "method": method.metadata(),
                "input_frames": len(frames), "output_frames": len(frames) * 2,
                "generated_frames": len(frames) - 1, "input_fps": fps, "output_fps": 2 * fps,
                "duration_seconds": len(frames) / fps,
                "mean_interpolation_ms": float(np.mean(latencies) * 1000),
                "generated_frames_per_second": float(1 / np.mean(latencies)),
                "end_to_end_seconds": time.perf_counter() - start, "audio": False,
                "content_size": [frames[0].shape[1], frames[0].shape[0]],
                "export": "H.264/yuv420p; even dimensions padded if needed",
                "endpoint": "duplicate final frame once to preserve CFR duration"}
    write_json(output.with_suffix(".json"), metadata)
    return metadata


def make_demo_video(output="outputs/synthetic_input.mp4"):
    encode_video([synthetic_frame(i) for i in range(36)], output, 12)
    write_json(Path(output).with_suffix(".json"), {
        "source": "Deterministic synthetic animation; not a real-world sample",
        "fps": 12, "frames": 36, "duration_seconds": 3})
    return Path(output)


def montage_video(input_path, result_path, output="outputs/demo_comparison.mp4"):
    """Original on the left (frame duplication), interpolated on the right."""
    original, fps = read_video(input_path)
    interpolated, result_fps = read_video(result_path)
    if len(interpolated) != 2 * len(original) or not np.isclose(result_fps, 2 * fps):
        raise ValueError("Montage expects the matching x2 interpolation output.")
    import json
    source_metadata = Path(input_path).with_suffix(".json")
    source_info = json.loads(source_metadata.read_text()) if source_metadata.is_file() else {}
    synthetic = bool(source_info.get(
        "synthetic", "synthetic" in str(source_info.get("source", "")).lower()))

    def frames():
        for index, frame in enumerate(interpolated):
            left = original[index // 2].copy()
            right = frame.copy()
            if left.shape != right.shape:
                raise ValueError("Montage inputs must have matching even frame dimensions.")
            for image, label in ((left, "INPUT (frame duplication)"), (right, "INTERPOLATED x2")):
                cv2.rectangle(image, (0, 0), (image.shape[1], 25), (15, 23, 42), -1)
                cv2.putText(image, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (240, 240, 240), 1, cv2.LINE_AA)
                if synthetic:
                    cv2.rectangle(image, (0, image.shape[0] - 23),
                                  (image.shape[1], image.shape[0]), (15, 23, 42), -1)
                    cv2.putText(image, "SYNTHETIC DEMO", (8, image.shape[0] - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 190, 92), 1, cv2.LINE_AA)
            yield np.concatenate([left, right], axis=1).astype(np.float32) / 255

    result = encode_video(frames(), output, result_fps)
    interpolation_metadata = Path(result_path).with_suffix(".json")
    provenance = json.loads(interpolation_metadata.read_text()) if interpolation_metadata.is_file() else {}
    write_json(Path(output).with_suffix(".json"), {"synthetic": synthetic,
               "description": "Left: duplicated input frames; right: interpolated video",
               "fps": result_fps, "duration_seconds": len(interpolated) / result_fps,
               "interpolation": provenance})
    return result
