"""Generate aligned videos and lossless frames for synchronized inspection."""

import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from .io import read_image, to_uint8, validate_pair, write_image, write_json
from .evaluate import quality
from .video import encode_video, read_video

METHOD_NAMES = ("blending", "flow", "rife")


def cleanup_comparison(state):
    if state and state.get("folder"):
        # Only delete directories created by this feature, never an uploaded file.
        folder = Path(state["folder"])
        if folder.name.startswith("vfi-compare-"):
            shutil.rmtree(folder, ignore_errors=True)


def generate_comparison(input_path, methods, progress=None, reference_stride=0):
    if tuple(method.name for method in methods) != METHOD_NAMES:
        raise ValueError("Comparison requires blending, flow and rife, in that order.")
    if reference_stride not in (0, 2, 4):
        raise ValueError("Reference mode must keep every 2nd or 4th frame, or be disabled.")
    source_frames, source_fps = read_video(input_path)
    frames = source_frames[::reference_stride] if reference_stride else source_frames
    fps = source_fps / reference_stride if reference_stride else source_fps
    if len(frames) < 2:
        raise ValueError("The source video is too short for the selected frame removal mode.")
    folder = Path(tempfile.mkdtemp(prefix="vfi-compare-"))
    state = {"folder": str(folder), "input_fps": fps, "output_fps": 2 * fps,
             "input_frames": len(frames), "output_frames": 2 * len(frames),
             "frame_paths": {}, "videos": {}, "metrics": [],
             "reference_stride": reference_stride, "source_fps": source_fps,
             "reference_paths": [None] * (2 * len(frames)), "frame_quality": {}}
    total, completed = 3 * (len(frames) - 1), 0
    try:
        originals = []
        for index, frame in enumerate(frames):
            path = folder / "originals" / f"{index:05d}.png"
            write_image(path, frame.astype(np.float32) / 255)
            originals.append(str(path))
        if reference_stride:
            for index in range(2 * len(frames) - 1):
                if index % 2 == 0:
                    path = originals[index // 2]
                else:
                    source_index = index * reference_stride // 2
                    path = str(folder / "reference" / f"{source_index:05d}.png")
                    write_image(path, source_frames[source_index].astype(np.float32) / 255)
                state["reference_paths"][index] = path
        for method in methods:
            first = frames[0].astype(np.float32) / 255
            method.interpolate(first, frames[1].astype(np.float32) / 255)  # warmup
            paths, latencies, frame_scores = [], [], []
            for index, following in enumerate(frames[1:]):
                last = following.astype(np.float32) / 255
                method.synchronize()
                start = time.perf_counter()
                middle = method.interpolate(first, last)
                method.synchronize()
                latencies.append((time.perf_counter() - start) * 1000)
                validate_pair(first, middle)
                if reference_stride:
                    reference = read_image(state["reference_paths"][2 * index + 1])
                    middle_scores = quality(reference, middle)
                    original_scores = {"psnr_db": float("inf"), "ssim": 1.0}
                else:
                    middle_scores, original_scores = None, None
                frame_scores.extend([original_scores, middle_scores])
                path = folder / method.name / f"middle_{index:05d}.png"
                write_image(path, middle)
                paths.extend([originals[index], str(path)])
                first = last
                completed += 1
                if progress:
                    progress(completed / total,
                             desc=f"{method.name}: pair {index + 1}/{len(frames) - 1}")
            paths.extend([originals[-1], originals[-1]])
            frame_scores.extend([{"psnr_db": float("inf"), "ssim": 1.0}
                                 if reference_stride else None, None])
            output = folder / f"{method.name}_x2.mp4"
            encode_video((read_image(path) for path in paths), output, 2 * fps)
            state["frame_paths"][method.name] = paths
            state["frame_quality"][method.name] = frame_scores
            state["videos"][method.name] = str(output)
            state["metrics"].append([method.name, method.device, round(float(np.mean(latencies)), 2)])
        write_json(folder / "comparison.json", {
            "input_fps": fps, "output_fps": 2 * fps, "input_frames": len(frames),
            "output_frames": len(frames) * 2,
            "inspection": "RGB PNG before H.264 compression; no inference when selecting frames",
            "endpoint": "last output frame repeats last original",
            "methods": [method.metadata() for method in methods],
            "source_fps": source_fps, "reference_stride": reference_stride,
            "quality_protocol": "RGB float32 [0,1], full frame before PNG quantization and MP4; "
                                "withheld original midpoints only; copied originals labelled separately; "
                                "final repeated frame not evaluated; zoom does not change scores",
            "frame_quality": state["frame_quality"],
        })
        return state
    except BaseException:
        cleanup_comparison(state)
        raise


def select_frame(state, index, zoom=1):
    if not state:
        raise ValueError("Generate the three-method comparison first.")
    index = max(0, min(int(index), state["output_frames"] - 1))
    if index == state["output_frames"] - 1:
        kind = "REPEATED ORIGINAL at the end"
    elif index % 2 == 0:
        kind = f"ORIGINAL · input frame {index // 2}"
    else:
        kind = f"GENERATED · between input frames {index // 2} and {index // 2 + 1}"
    if not 1 <= zoom <= 4:
        raise ValueError("Zoom must be between 1 and 4.")
    pictures = []
    for name in METHOD_NAMES:
        picture = to_uint8(read_image(state["frame_paths"][name][index]))
        if zoom > 1:
            height, width = picture.shape[:2]
            crop_h, crop_w = max(1, int(height / zoom)), max(1, int(width / zoom))
            y, x = (height - crop_h) // 2, (width - crop_w) // 2
            picture = cv2.resize(picture[y:y + crop_h, x:x + crop_w], (width, height),
                                 interpolation=cv2.INTER_NEAREST)
        pictures.append(picture)
    description = (f"**Frame {index} / {state['output_frames'] - 1}** · "
                   f"**{index / state['output_fps']:.3f} s** · **{kind}**\n\n"
                   "The same frame index and time in all three results. "
                   "Images are PNG frames before MP4 compression.")
    return index, description, pictures


def selected_frame_quality(state, index):
    """Return the aligned reference, cached full-frame scores and their meaning."""
    if not state:
        return None, [], "Generate a comparison to inspect frame quality."
    index = max(0, min(int(index), state["output_frames"] - 1))
    unavailable = [[name, "N/A", "N/A"] for name in METHOD_NAMES]
    if not state.get("reference_stride"):
        return None, unavailable, (
            "No reference frame is available in interpolation mode. Upload the original "
            "higher-FPS video and select a reference evaluation mode to measure PSNR and SSIM.")
    if index == state["output_frames"] - 1:
        return None, unavailable, "The final frame is repeated for export and is not evaluated."
    reference = to_uint8(read_image(state["reference_paths"][index]))
    rows = []
    for name in METHOD_NAMES:
        scores = state["frame_quality"][name][index]
        psnr = f"{scores['psnr_db']:.2f}" if np.isfinite(scores["psnr_db"]) else "∞ (identical)"
        rows.append([name, psnr, f"{scores['ssim']:.4f}"])
    if index % 2 == 0:
        explanation = ("Copied original frame: identical by construction. These scores "
                       "do not measure interpolation quality; select a GENERATED frame.")
    else:
        source_index = index * state["reference_stride"] // 2
        explanation = (f"Compared against withheld source frame {source_index}, "
                       f"at {index / state['output_fps']:.3f} s. "
                       "PSNR ↑ and SSIM ↑: higher is better. "
                       "Scores use the full RGB frame before compression; zoom does not change them.")
    return reference, rows, explanation
