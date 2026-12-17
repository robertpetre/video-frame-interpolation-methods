"""Seeded subset of Vimeo90K's test triplets, preserving the original PNG bytes."""

import hashlib
import random
import re
from pathlib import Path

from .data import download, load_manifest
from .io import read_image, write_json

VIMEO_REPO = "paschalc24/vimeo-90k-test-full"
VIMEO_REVISION = "7af0ffe8b63dabcadb4dee8cf8c543e269dffb5b"
VIMEO_SOURCE = "https://github.com/anchen1011/toflow#vimeo90k-dataset"
VIMEO_SHARDS = (
    ("test-00000-of-00004.parquet", "47aae9eb9c08b43405664111233fe998565b255995f632ba675522e8c4e0f4b5"),
    ("test-00001-of-00004.parquet", "43010b33bd1a6dad66d8b1b2a6bce3146cd97fe9cf492da5684b8e31b541c974"),
    ("test-00002-of-00004.parquet", "5e6f83c7b2ec60a9b6bf418ca382332d41e8b6e5a40a1ff151ef5470371e7c81"),
    ("test-00003-of-00004.parquet", "1289b168ccd6022c6c4e76c772eb87994db6b79d2518ed4c92057b30db9e1db7"),
)
TEST_SIZE = 3782


def select_test_indices(total, count=200, seed=2026):
    if not 1 <= count <= total:
        raise ValueError(f"--count must be between 1 and {total} test triplets.")
    # Python's seeded sample; selected indices are also persisted in the manifest.
    return sorted(random.Random(seed).sample(range(total), count))


def prepare_vimeo(root="data/vimeo90k", count=200, seed=2026):
    selected = select_test_indices(TEST_SIZE, count, seed)
    root = Path(root).resolve()
    destination = root / "manifest.json"
    if destination.exists():
        manifest, _ = load_manifest(destination)
        selection = manifest.get("selection", {})
        if (selection.get("indices") != selected or selection.get("seed") != seed
                or len(manifest["samples"]) != count
                or manifest.get("source_revision") != VIMEO_REVISION):
            raise FileExistsError("A different Vimeo subset exists here; use a new --root directory.")
        for sample in manifest["samples"]:
            for key, expected in sample["sha256"].items():
                if hashlib.sha256((root / sample[key]).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Vimeo PNG checksum mismatch: {sample[key]}")
        return destination
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Vimeo preparation requires pip install -e '.[vimeo]'.") from exc

    # These are only the test split, not the much larger training+test archive.
    archives, provenance = [], []
    for filename, expected in VIMEO_SHARDS:
        path = root / "archives" / filename
        url = f"https://huggingface.co/datasets/{VIMEO_REPO}/resolve/{VIMEO_REVISION}/data/{filename}"
        print(f"Vimeo90K test: downloading/checking {filename}", flush=True)
        info = download(url, path)
        if info["sha256"] != expected:
            raise ValueError(f"Vimeo archive checksum mismatch: {filename}; remove it and retry.")
        archives.append(path)
        provenance.append(info)
    parquet_files = [pq.ParquetFile(path) for path in archives]
    total = sum(file.metadata.num_rows for file in parquet_files)
    if total != TEST_SIZE:
        raise ValueError(f"Expected the {TEST_SIZE}-triplet test split, found {total} rows.")

    records, offset = [], 0
    for file in parquet_files:
        for group in range(file.num_row_groups):
            size = file.metadata.row_group(group).num_rows
            wanted = [index for index in selected if offset <= index < offset + size]
            if wanted:
                table = file.read_row_group(group, columns=["im1", "im2", "im3", "sequence_id"])
                for index in wanted:
                    row = table.slice(index - offset, 1).to_pylist()[0]
                    source_id = row["sequence_id"]
                    if not re.fullmatch(r"\d{5}/\d{4}", source_id):
                        raise ValueError(f"Unexpected Vimeo sequence id: {source_id}")
                    record = {"id": source_id.replace("/", "_"), "source_id": source_id,
                              "source": "Vimeo90K test", "test_row_index": index,
                              "height": 256, "width": 448, "sha256": {},
                              "roi": [0.35, 0.25, 0.65, 0.65]}
                    for key, column in (("frame0", "im1"), ("reference", "im2"), ("frame1", "im3")):
                        content = row[column]["bytes"]
                        if not content or not content.startswith(b"\x89PNG\r\n\x1a\n"):
                            raise ValueError(f"Expected original PNG bytes: {source_id}/{column}")
                        relative = f"sequences/{source_id}/{column}.png"
                        path = root / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(content)
                        if read_image(path).shape != (256, 448, 3):
                            raise ValueError(f"Unexpected Vimeo dimensions: {relative}")
                        record[key] = relative
                        record["sha256"][key] = hashlib.sha256(content).hexdigest()
                    records.append(record)
            offset += size
    if len(records) != count or len({record["id"] for record in records}) != count:
        raise ValueError("Vimeo subset contains missing or duplicate triplets.")
    manifest = {"dataset": f"Vimeo90K test subset ({count}/{total})", "version": 1,
                "description": "Seeded selection from test only; original PNGs; no resize or augmentation.",
                "source": VIMEO_SOURCE, "mirror": f"https://huggingface.co/datasets/{VIMEO_REPO}",
                "source_revision": VIMEO_REVISION, "provenance": provenance,
                "selection": {"split": "test", "population": total, "count": count,
                              "seed": seed, "indices": selected,
                              "algorithm": "sorted(random.Random(seed).sample(range(total), count))",
                              "selected_before_inference": True},
                "protocol": "im1 + im3 -> predict im2; im2 is evaluation reference only",
                "visual_examples": [record["id"] for record in records[:3]], "samples": records}
    write_json(destination, manifest)
    print(f"Prepared {count} test triplets ({3 * count} original PNGs): {destination}", flush=True)
    return destination
