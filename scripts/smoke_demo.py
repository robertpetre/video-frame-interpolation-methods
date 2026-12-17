"""Exercise actual Gradio upload, inference and download through its local API."""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from gradio_client import Client, handle_file

from vfi.methods import METHOD_NAMES
from vfi.video import make_demo_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHOD_NAMES, default="blending")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--comparison", action="store_true",
                        help="Test all methods and the shared frame selector")
    parser.add_argument("--reference-stride", choices=[0, 2, 4], type=int, default=0,
                        help="With --comparison, withhold original frames for PSNR/SSIM")
    parser.add_argument("--methods", nargs="+", choices=METHOD_NAMES, default=list(METHOD_NAMES))
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.reference_stride and not args.comparison:
        parser.error("--reference-stride requires --comparison")
    root = Path(__file__).resolve().parents[1]
    video = args.input.resolve() if args.input else root / "outputs/synthetic_input.mp4"
    if not video.is_file():
        make_demo_video(video)
    log_path = root / "outputs/gradio-smoke.log"
    environment = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False",
                   "MPLCONFIGDIR": str(root / ".mplconfig")}
    address = f"http://127.0.0.1:{args.port}"
    with log_path.open("w") as log:
        process = subprocess.Popen([sys.executable, "-m", "vfi.cli", "app", "--port", str(args.port),
                                    "--device", "cpu"], cwd=root, stdout=log, stderr=log,
                                   env=environment)
        try:
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError(log_path.read_text())
                try:
                    with urllib.request.urlopen(address + "/config", timeout=1) as response:
                        json.load(response)
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError("Gradio startup timed out: " + log_path.read_text())
            client = Client(address, verbose=False)
            if args.comparison:
                from PIL import Image
                import numpy as np
                def path_value(value):
                    return value.get("value") if isinstance(value, dict) else value

                result = client.predict({"video": handle_file(str(video))}, 1, args.reference_stride,
                                        args.methods, args.lpips, api_name="/compare")
                if "GENERATED" not in result[9] or len(result[10]) != len(args.methods):
                    raise AssertionError("Comparison did not return selected results at a midpoint.")
                playback = result[-1]
                if isinstance(playback, dict):
                    playback = playback["video"]
                elif isinstance(playback, (tuple, list)):
                    playback = playback[0]
                if not Path(playback).is_file():
                    raise AssertionError("The synchronized comparison video is missing.")
                import cv2
                capture = cv2.VideoCapture(str(playback))
                try:
                    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                    assert frame_count > 2 and width >= 48 * (len(args.methods) + 1)
                finally:
                    capture.release()
                selected = client.predict(2, 1, api_name="/inspect_frame")
                if "ORIGINAL" not in selected[1] or "Frame 2 /" not in selected[1]:
                    raise AssertionError("Shared selector did not select the requested index.")
                pictures = [np.array(Image.open(path_value(selected[2 + METHOD_NAMES.index(name)])))
                            for name in args.methods]
                for picture in pictures[1:]:
                    np.testing.assert_array_equal(pictures[0], picture)
                selected = client.predict(3, 2, api_name="/inspect_frame")
                if "GENERATED" not in selected[1] or "Frame 3 /" not in selected[1]:
                    raise AssertionError("Generated frame selection failed.")
                if not all(Path(path_value(selected[2 + METHOD_NAMES.index(name)])).is_file()
                           for name in args.methods):
                    raise AssertionError("Frame selector did not return all selected images.")
                quality_table = selected[7]
                quality_rows = quality_table["data"] if isinstance(quality_table, dict) else quality_table
                if args.reference_stride:
                    if "withheld source frame" not in selected[8] or len(quality_rows) != len(args.methods):
                        raise AssertionError("Reference metrics are missing for the selected frame.")
                    for row in quality_rows:
                        float(row[1])
                        if not -1 <= float(row[2]) <= 1:
                            raise AssertionError("Invalid SSIM score.")
                        if args.lpips and float(row[3]) < 0:
                            raise AssertionError("Invalid LPIPS score.")
                        if not args.lpips and row[3] != "N/A":
                            raise AssertionError("Disabled LPIPS should be N/A.")
                    reference = selected[6]
                    if isinstance(reference, dict):
                        reference = reference.get("value")
                    if not reference or not Path(reference).is_file():
                        raise AssertionError("Aligned reference image is missing.")
                    unzoomed = client.predict(3, 1, api_name="/inspect_frame")
                    if unzoomed[7] != selected[7]:
                        raise AssertionError("Zoom incorrectly changed full-frame scores.")
                    print("Live selected-frame PSNR/SSIM/LPIPS + reference alignment + zoom independence: PASSED")
                elif any(row[1:] != ["N/A", "N/A", "N/A"] for row in quality_rows):
                    raise AssertionError("Metrics must be unavailable without a reference.")
                for name in set(METHOD_NAMES) - set(args.methods):
                    update = selected[2 + METHOD_NAMES.index(name)]
                    if not isinstance(update, dict) or update.get("visible") is not False:
                        raise AssertionError("Unselected methods should be hidden.")
                print("Live Gradio generation + synchronized video playback + frames + zoom: PASSED")
                return
            # gr.Video accepts VideoData, containing a nested FileData video field.
            result = client.predict({"video": handle_file(str(video))}, args.method, api_name="/run")
            info = json.loads(result[2])
            if info["Method"] != args.method or info["Output FPS"] != 2 * info["Input FPS"]:
                raise AssertionError("Incorrect video interpolation metadata.")
            if not Path(result[1]).is_file():
                raise AssertionError("Gradio did not return a downloadable video.")
            print("Live Gradio upload -> interpolation -> MP4 download: PASSED")
            print(json.dumps(info, ensure_ascii=False, indent=2))
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
