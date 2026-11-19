"""Package application code and essential examples for Colab."""

import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
destination = root / "dist/vfi-m2-source.zip"
destination.parent.mkdir(exist_ok=True)
files = [root / "README.md", root / "pyproject.toml", root / ".gitignore"]
if (root / "requirements-macos-py312.lock.txt").is_file():
    files.append(root / "requirements-macos-py312.lock.txt")
for directory in ("vfi", "tests", "notebooks"):
    files.extend(p for p in (root / directory).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts
                 and p.suffix in {".py", ".ipynb"}
                 and p.name not in {"report.py", "short_report.py", "test_short_report.py"})
for relative in ("scripts/package_source.py",
                 "scripts/prepare_test_clip.py", "scripts/smoke_demo.py",
                 "test_videos/mobile_7_5fps.mp4", "test_videos/mobile_7_5fps.json",
                 "test_videos/mobile_original_30fps.mp4",
                 "test_videos/README.md"):
    if (root / relative).is_file():
        files.append(root / relative)
with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, path.relative_to(root))
print(destination)
