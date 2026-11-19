"""Prepare short natural-video inputs from Xiph's Mobile and Calendar sequence."""

from pathlib import Path

import cv2
import numpy as np

from vfi.data import download
from vfi.io import write_json
from vfi.video import encode_video, read_video


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "data/xiph/mobile_cif.y4m"
    provenance = download("https://media.xiph.org/video/derf/y4m/mobile_cif.y4m", source)
    capture = cv2.VideoCapture(str(source))
    frames = []
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    try:
        if not capture.isOpened() or not 29 < source_fps <= 30:
            raise ValueError("Expected the official approximately 30 FPS Mobile CIF sequence.")
        for _ in range(120):
            ok, bgr = capture.read()
            if not ok:
                raise ValueError("Source contains fewer than 120 readable frames.")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    destination = root / "test_videos"
    destination.mkdir(exist_ok=True)
    for stride, filename in ((2, "mobile_15fps.mp4"), (4, "mobile_7_5fps.mp4")):
        output = destination / filename
        encode_video((frame.astype(np.float32) / 255 for frame in frames[::stride]),
                     output, source_fps / stride)
        metadata = {"title": "Mobile and Calendar", "synthetic": False,
                    "collection": "https://media.xiph.org/video/derf/", "source": provenance,
                    "source_fps": source_fps, "duration_seconds": 120 / source_fps,
                    "keep_every_nth_frame": stride,
                    "fps": source_fps / stride, "frames": len(frames[::stride]),
                    "size": [352, 288], "encoding": "H.264, CRF 18, no audio",
                    "purpose": "Visual interpolation demonstration, not the M2 benchmark"}
        write_json(output.with_suffix(".json"), metadata)
        decoded, fps = read_video(output)
        assert len(decoded) == metadata["frames"] and np.isclose(fps, metadata["fps"])
        print(f"{output}: {len(decoded)} frames, {fps} FPS, {len(decoded) / fps} seconds")
    encode_video((frame.astype(np.float32) / 255 for frame in frames),
                 destination / "mobile_original_30fps.mp4", source_fps)


if __name__ == "__main__":
    main()
