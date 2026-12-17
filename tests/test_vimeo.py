"""Selection, split provenance and original-byte extraction without external downloads."""

import hashlib
import json
import shutil

import cv2
import numpy as np
import pytest

from vfi.data import load_manifest
from vfi.vimeo import prepare_vimeo, select_test_indices


def test_subset_is_seeded_unique_and_covers_only_test_indices():
    indices = select_test_indices(3782, 200, 2026)
    assert len(indices) == len(set(indices)) == 200
    assert indices == sorted(indices)
    assert 0 <= min(indices) <= max(indices) < 3782
    assert indices == select_test_indices(3782, 200, 2026)
    assert indices != select_test_indices(3782, 200, 2027)
    for count in (0, -1, 3783):
        with pytest.raises(ValueError, match="count"):
            select_test_indices(3782, count)


def test_parquet_subset_preserves_pngs_midpoint_roles_and_provenance(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    import vfi.vimeo as vimeo

    rows = []
    for index in range(6):
        row = {"sequence_id": f"{index + 1:05d}/0001"}
        for frame in (1, 2, 3):
            image = np.full((256, 448, 3), [index * 10, frame * 40, 100], np.uint8)
            ok, data = cv2.imencode(".png", image)
            assert ok
            row[f"im{frame}"] = {"bytes": data.tobytes(), "path": None}
        rows.append(row)
    fixtures, shards = {}, []
    for index in range(2):
        filename = f"test-{index}.parquet"
        source = tmp_path / filename
        pq.write_table(pa.Table.from_pylist(rows[index * 3:(index + 1) * 3]), source,
                       row_group_size=2)
        checksum = hashlib.sha256(source.read_bytes()).hexdigest()
        fixtures[filename] = source
        shards.append((filename, checksum))
    calls = []

    def download_fixture(url, destination):
        calls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixtures[destination.name], destination)
        return {"url": url, "file": destination.name,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}

    monkeypatch.setattr(vimeo, "VIMEO_SHARDS", shards)
    monkeypatch.setattr(vimeo, "TEST_SIZE", 6)
    monkeypatch.setattr(vimeo, "download", download_fixture)
    manifest_path = prepare_vimeo(tmp_path / "subset", count=3, seed=2026)
    manifest, root = load_manifest(manifest_path)
    indices = select_test_indices(6, 3, 2026)
    assert [sample["test_row_index"] for sample in manifest["samples"]] == indices
    assert manifest["selection"]["split"] == "test"
    assert manifest["source_revision"] == vimeo.VIMEO_REVISION
    assert all(vimeo.VIMEO_REVISION in url for url in calls)
    assert manifest["selection"]["selected_before_inference"] is True
    for sample, index in zip(manifest["samples"], indices):
        assert sample["source_id"] == rows[index]["sequence_id"]
        for key, frame in (("frame0", 1), ("reference", 2), ("frame1", 3)):
            content = (root / sample[key]).read_bytes()
            assert content == rows[index][f"im{frame}"]["bytes"]
            assert sample["sha256"][key] == hashlib.sha256(content).hexdigest()
    before = len(calls)
    assert prepare_vimeo(root, 3, 2026) == manifest_path
    assert len(calls) == before  # cached preparation needs no network or new selection
    with pytest.raises(FileExistsError, match="different"):
        prepare_vimeo(root, 3, 2027)
    (root / manifest["samples"][0]["reference"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        prepare_vimeo(root, 3, 2026)
    assert json.loads(manifest_path.read_text())["selection"]["indices"] == indices
