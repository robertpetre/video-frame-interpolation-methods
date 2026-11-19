"""Public Middlebury triplets and a deterministic synthetic demonstration."""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .io import read_image, write_image, write_json

MIDDLEBURY_BASE = "https://vision.middlebury.edu/flow/data/comp/zip/"


def download(url, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        temporary = target.with_suffix(target.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "VFI-M2/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return {"url": url, "file": target.name,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Unsafe path in archive.")
        source.extractall(destination)


def prepare_middlebury(root="data/middlebury"):
    root = Path(root).resolve()
    provenance = []
    for filename in ("other-color-twoframes.zip", "other-gt-interp.zip"):
        archive = root / "archives" / filename
        provenance.append(download(MIDDLEBURY_BASE + filename, archive))
        safe_extract(archive, root)
    records = []
    for first in sorted(root.glob("**/frame10.png")):
        if "other-data" not in first.parts:
            continue
        last = first.with_name("frame11.png")
        reference = root / "other-gt-interp" / first.parent.name / "frame10i11.png"
        if not last.is_file() or not reference.is_file():
            continue
        image = read_image(first)
        records.append({"id": first.parent.name, "source": "Middlebury OTHER",
                        "frame0": str(first.relative_to(root)),
                        "frame1": str(last.relative_to(root)),
                        "reference": str(reference.relative_to(root)),
                        "height": image.shape[0], "width": image.shape[1],
                        "tags": [], "roi": [0.35, 0.25, 0.65, 0.65]})
    if not records:
        raise RuntimeError("No complete Middlebury triplets found; check archive layout.")
    # Fixed selection by scene name, independent of model predictions.
    preferred = ["RubberWhale", "Urban3", "Grove2"]
    selected = [name for name in preferred if any(r["id"] == name for r in records)]
    manifest = {"dataset": "Middlebury OTHER", "version": 1,
                "description": "All complete official color interpolation triplets; no resizing.",
                "provenance": provenance, "visual_examples": selected or [r["id"] for r in records[:3]],
                "samples": records}
    write_json(root / "manifest.json", manifest)
    return root / "manifest.json"


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    records = manifest.get("samples", [])
    if not records:
        raise ValueError("Manifest contains no samples.")
    seen = set()
    for record in records:
        name = record["id"]
        if name in seen or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Duplicate or unsafe sample id: {name}")
        seen.add(name)
        for key in ("frame0", "frame1", "reference"):
            resolved = (path.parent / record[key]).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(resolved)
    return manifest, path.parent


def synthetic_frame(index, height=192, width=320):
    """Clearly labelled synthetic textured translation; not a natural-video benchmark."""
    rng = np.random.default_rng(2026)
    texture = rng.uniform(0.1, 0.45, (height, width, 3)).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (3, 3), 0)
    x = 24 + index * 2
    cv2.rectangle(texture, (x, 45), (x + 70, 130), (0.9, 0.25, 0.12), -1)
    for offset in range(0, 65, 8):
        cv2.line(texture, (x + offset, 48), (x + offset, 127), (0.25, 0.8, 0.9), 2)
    cv2.circle(texture, (width - 50 - index, 75), 22, (0.2, 0.85, 0.4), -1)
    return texture


def prepare_synthetic(root="data/synthetic"):
    root = Path(root).resolve()
    records = []
    for number, center in enumerate((4, 12, 20)):
        sample_id = f"translation_{number:02d}"
        record = {"id": sample_id, "source": "Synthetic translation (smoke test only)",
                  "tags": ["synthetic", "translation"], "height": 192, "width": 320,
                  "roi": [0.08, 0.2, 0.55, 0.75]}
        for key, index in (("frame0", center - 1), ("reference", center), ("frame1", center + 1)):
            name = f"{sample_id}/{key}.png"
            write_image(root / name, synthetic_frame(index))
            record[key] = name
        records.append(record)
    write_json(root / "manifest.json", {"dataset": "Synthetic smoke test", "version": 1,
               "description": "Generated test data, not a natural-video benchmark.",
               "visual_examples": [r["id"] for r in records], "samples": records})
    return root / "manifest.json"
