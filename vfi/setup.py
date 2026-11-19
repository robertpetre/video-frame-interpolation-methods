"""Download the pinned upstream inference code and the authors' paper weights."""

import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .data import safe_extract
from .io import write_json
from .methods import RIFE_COMMIT, RIFE_SHA256, RIFE_URL, RIFE_WEIGHTS_URL


def setup_rife(repo="external/RIFE", weights="weights/rife/flownet.pkl"):
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError("Install download dependencies: pip install -e '.[rife]'.") from exc
    repo, weights = Path(repo).resolve(), Path(weights).resolve()
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", RIFE_URL + ".git", str(repo)], check=True)
        subprocess.run(["git", "checkout", "--detach", RIFE_COMMIT], cwd=repo, check=True)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if actual != RIFE_COMMIT:
        raise RuntimeError(f"RIFE source differs from pinned commit {RIFE_COMMIT}; "
                           "use a separate source directory via --rife-repo.")
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.is_file():
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "rife-paper.download"
            result = gdown.download(id="1h42aGYPNJn2q8j_GVkS_yDu__G_UZ2GX",
                                    output=str(archive), quiet=False)
            if result is None:
                raise RuntimeError(f"Download unavailable. Obtain paper RIFE weights at {RIFE_WEIGHTS_URL}")
            if zipfile.is_zipfile(archive):
                extracted = Path(temporary) / "extracted"
                safe_extract(archive, extracted)
                candidates = sorted(extracted.rglob("flownet.pkl"))
                if len(candidates) != 1:
                    raise RuntimeError("Expected exactly one flownet.pkl in official checkpoint archive.")
                shutil.copyfile(candidates[0], weights)
            else:
                # The official link may serve the raw checkpoint instead of a zip.
                shutil.copyfile(archive, weights)
    checksum = hashlib.sha256(weights.read_bytes()).hexdigest()
    if checksum != RIFE_SHA256:
        raise RuntimeError("Checkpoint SHA-256 differs from the verified paper RIFE weights. "
                           f"Expected {RIFE_SHA256}; found {checksum}.")
    provenance = {"source": RIFE_URL, "commit": actual, "checkpoint_url": RIFE_WEIGHTS_URL,
                  "checkpoint_sha256": checksum,
                  "architecture": "paper IFNet (not RIFE_m, HD or Practical-RIFE)"}
    write_json(weights.parent / "provenance.json", provenance)
    return provenance
