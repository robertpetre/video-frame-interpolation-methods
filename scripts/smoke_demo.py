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

from vfi.video import make_demo_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["blending", "flow", "rife"], default="blending")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--comparison", action="store_true",
                        help="Test all methods and the shared frame selector")
    parser.add_argument("--reference-stride", choices=[0, 2, 4], type=int, default=0,
                        help="With --comparison, withhold original frames for PSNR/SSIM")
    args = parser.parse_args()
    if args.reference_stride and not args.comparison:
        parser.error("--reference-stride requires --comparison")
    root = Path(__file__).resolve().parents[1]
    video = root / "outputs/synthetic_input.mp4"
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
                result = client.predict({"video": handle_file(str(video))}, 1, args.reference_stride,
                                        api_name="/compare")
                if "GENERATED" not in result[7] or len(result[8]) != 3:
                    raise AssertionError("Comparison did not return three results at a midpoint.")
                selected = client.predict(2, 1, api_name="/inspect_frame")
                if "ORIGINAL" not in selected[1] or "Frame 2 /" not in selected[1]:
                    raise AssertionError("Shared selector did not select the requested index.")
                pictures = [np.array(Image.open(path)) for path in selected[2:5]]
                for picture in pictures[1:]:
                    np.testing.assert_array_equal(pictures[0], picture)
                selected = client.predict(3, 2, api_name="/inspect_frame")
                if "GENERATED" not in selected[1] or "Frame 3 /" not in selected[1]:
                    raise AssertionError("Generated frame selection failed.")
                if not all(Path(path).is_file() for path in selected[2:5]):
                    raise AssertionError("Frame selector did not return all three images.")
                quality_table = selected[6]
                quality_rows = quality_table["data"] if isinstance(quality_table, dict) else quality_table
                if args.reference_stride:
                    if "withheld source frame" not in selected[7] or len(quality_rows) != 3:
                        raise AssertionError("Reference metrics are missing for the selected frame.")
                    for row in quality_rows:
                        float(row[1])
                        if not -1 <= float(row[2]) <= 1:
                            raise AssertionError("Invalid SSIM score.")
                    reference = selected[5]
                    if isinstance(reference, dict):
                        reference = reference.get("value")
                    if not reference or not Path(reference).is_file():
                        raise AssertionError("Aligned reference image is missing.")
                    unzoomed = client.predict(3, 1, api_name="/inspect_frame")
                    if unzoomed[6] != selected[6]:
                        raise AssertionError("Zoom incorrectly changed full-frame scores.")
                    print("Live selected-frame PSNR/SSIM + reference alignment + zoom independence: PASSED")
                elif any(row[1:] != ["N/A", "N/A"] for row in quality_rows):
                    raise AssertionError("Metrics must be unavailable without a reference.")
                print("Live Gradio all-method generation + synchronized frames + zoom: PASSED")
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
