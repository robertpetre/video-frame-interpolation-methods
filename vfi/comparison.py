"""Generate aligned videos and lossless frames for synchronized inspection."""

import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from .io import read_image, to_uint8, validate_pair, write_image, write_json
from .evaluate import quality
from .methods import METHOD_NAMES
from .video import encode_video, read_video


def cleanup_comparison(state):
    if state and state.get("folder"):
        # Only delete directories created by this feature, never an uploaded file.
        folder = Path(state["folder"])
        if folder.name.startswith("vfi-compare-"):
            shutil.rmtree(folder, ignore_errors=True)


def encode_synchronized_playback(state):
    """Original source and all results on one timeline, preserving source cadence."""
    names = state["method_names"]
    labels = {"original": "Original (source)", "blending": "Blending",
              "flow": "Optical flow", "rife": "RIFE", "amt": "AMT-S"}
    header, footer = 32, 28
    # Stride 4 produces half the source FPS; repeat each result twice in the
    # composite so the original can retain every source frame. No interpolation
    # is added to the original panel, including in the no-reference mode.
    repeats = max(1, round(state["source_fps"] / state["output_fps"]))
    playback_fps = state["output_fps"] * repeats
    frame_count = state["output_frames"] * repeats
    state["playback_fps"], state["playback_frames"] = playback_fps, frame_count
    source_paths = state["source_frame_paths"]

    def frames():
        for playback_index in range(frame_count):
            index = playback_index // repeats
            source_index = int(playback_index * state["source_fps"] / playback_fps + 1e-8)
            panels = []
            for name in ["original", *names]:
                original = name == "original"
                path = (source_paths[min(source_index, len(source_paths) - 1)] if original else
                        state["frame_paths"][name][index])
                image = to_uint8(read_image(path))
                height, width = image.shape[:2]
                panel = np.full((height + header + footer, width, 3), (15, 23, 42), np.uint8)
                panel[header:header + height] = image
                native_fps = state["source_fps"] if original else state["output_fps"]
                label = f"{labels[name]} | {native_fps:.2f} FPS"
                text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
                font_scale = min(0.6, 0.6 * max(1, width - 12) / max(1, text_width))
                cv2.putText(panel, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            font_scale, (240, 240, 240), 1, cv2.LINE_AA)
                if original:
                    kind = "SOURCE" if source_index < len(source_paths) else "END HOLD"
                    display_index = min(source_index, len(source_paths) - 1)
                else:
                    kind = ("REPEATED" if index == state["output_frames"] - 1 else
                            "GENERATED" if index % 2 else "ORIGINAL")
                    display_index = index
                cv2.putText(panel, f"{display_index} | {playback_index / playback_fps:.3f}s | {kind}",
                            (6, header + height + 18), cv2.FONT_HERSHEY_SIMPLEX,
                            min(0.4, width / 560), (190, 210, 230), 1, cv2.LINE_AA)
                panels.append(panel)
            yield np.concatenate(panels, axis=1).astype(np.float32) / 255

    output = Path(state["folder"]) / "synchronized_comparison.mp4"
    encode_video(frames(), output, playback_fps)
    return str(output)


def generate_comparison(input_path, methods, progress=None, reference_stride=0, perceptual=None):
    names = [method.name for method in methods]
    if not names or len(set(names)) != len(names) or any(n not in METHOD_NAMES for n in names):
        raise ValueError("Select distinct methods from blending, flow, rife and amt.")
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
             "frame_paths": {}, "videos": {}, "metrics": [], "method_names": names,
             "reference_stride": reference_stride, "source_fps": source_fps,
             "reference_paths": [None] * (2 * len(frames)), "frame_quality": {}}
    total, completed = len(methods) * (len(frames) - 1), 0
    original_scores = {"psnr_db": float("inf"), "ssim": 1.0}
    if perceptual is not None:
        original_scores["lpips"] = 0.0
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
        # Cache the complete uploaded source for the original playback panel.
        # Reuse retained/reference PNGs; withheld frames still never reach a model.
        cached_source = {index * (reference_stride or 1): path
                         for index, path in enumerate(originals)}
        if reference_stride:
            cached_source.update({index * reference_stride // 2: path
                                  for index, path in enumerate(state["reference_paths"])
                                  if path is not None})
        source_paths = []
        for source_index, frame in enumerate(source_frames):
            path = cached_source.get(source_index)
            if path is None:
                path = str(folder / "source" / f"{source_index:05d}.png")
                write_image(path, frame.astype(np.float32) / 255)
            source_paths.append(path)
        state["source_frame_paths"] = source_paths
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
                    middle_scores = quality(reference, middle, perceptual)
                else:
                    middle_scores = None
                frame_scores.extend([dict(original_scores) if reference_stride else None, middle_scores])
                path = folder / method.name / f"middle_{index:05d}.png"
                write_image(path, middle)
                paths.extend([originals[index], str(path)])
                first = last
                completed += 1
                if progress:
                    progress(completed / total,
                             desc=f"{method.name}: pair {index + 1}/{len(frames) - 1}")
            paths.extend([originals[-1], originals[-1]])
            frame_scores.extend([dict(original_scores) if reference_stride else None, None])
            output = folder / f"{method.name}_x2.mp4"
            encode_video((read_image(path) for path in paths), output, 2 * fps)
            state["frame_paths"][method.name] = paths
            state["frame_quality"][method.name] = frame_scores
            state["videos"][method.name] = str(output)
            state["metrics"].append([method.name, method.device, round(float(np.mean(latencies)), 2)])
        if progress:
            progress(1, desc="Encoding synchronized side-by-side playback…")
        state["playback_video"] = encode_synchronized_playback(state)
        write_json(folder / "comparison.json", {
            "input_fps": fps, "output_fps": 2 * fps, "input_frames": len(frames),
            "output_frames": len(frames) * 2,
            "inspection": "RGB PNG before H.264 compression; no inference when selecting frames",
            "endpoint": "last output frame repeats last original",
            "playback": {"file": Path(state["playback_video"]).name,
                         "layout": "horizontal; original source first, then selected methods; labels outside image",
                         "fps": state["playback_fps"], "frames": state["playback_frames"],
                         "source_fps": source_fps, "source_frames": len(source_frames),
                         "method_fps": state["output_fps"], "method_frames": state["output_frames"],
                         "alignment": "one timeline; preserve source cadence; repeat lower-FPS frames",
                         "source_endpoint": "hold last source frame if output extends beyond source duration"},
            "methods": [method.metadata() for method in methods],
            "source_fps": source_fps, "reference_stride": reference_stride,
            "lpips": perceptual.metadata() if perceptual is not None else None,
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
        raise ValueError("Generate the comparison first.")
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
    for name in state["method_names"]:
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
                   "The same frame index and time in all selected results. "
                   "Images are PNG frames before MP4 compression.")
    return index, description, pictures


def selected_frame_quality(state, index):
    """Return the aligned reference, cached full-frame scores and their meaning."""
    if not state:
        return None, [], "Generate a comparison to inspect frame quality."
    index = max(0, min(int(index), state["output_frames"] - 1))
    unavailable = [[name, "N/A", "N/A", "N/A"] for name in state["method_names"]]
    if not state.get("reference_stride"):
        return None, unavailable, (
            "No reference frame is available in interpolation mode. Upload the original "
            "higher-FPS video and select a reference evaluation mode to measure PSNR, SSIM and optional LPIPS.")
    if index == state["output_frames"] - 1:
        return None, unavailable, "The final frame is repeated for export and is not evaluated."
    reference = to_uint8(read_image(state["reference_paths"][index]))
    rows = []
    for name in state["method_names"]:
        scores = state["frame_quality"][name][index]
        psnr = f"{scores['psnr_db']:.2f}" if np.isfinite(scores["psnr_db"]) else "∞ (identical)"
        lpips = f"{scores['lpips']:.4f}" if "lpips" in scores else "N/A"
        rows.append([name, psnr, f"{scores['ssim']:.4f}", lpips])
    if index % 2 == 0:
        explanation = ("Copied original frame: identical by construction. These scores "
                       "do not measure interpolation quality; select a GENERATED frame.")
    else:
        source_index = index * state["reference_stride"] // 2
        explanation = (f"Compared against withheld source frame {source_index}, "
                       f"at {index / state['output_fps']:.3f} s. "
                       "PSNR ↑ and SSIM ↑: higher is better. LPIPS ↓: lower is better (if enabled). "
                       "Scores use the full RGB frame before compression; zoom does not change them.")
    return reference, rows, explanation
