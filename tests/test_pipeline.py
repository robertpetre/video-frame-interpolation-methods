import json
import zipfile

import numpy as np
import pytest

from vfi.data import load_manifest, prepare_synthetic, safe_extract
from vfi.evaluate import evaluate
from vfi.methods import Blending
from vfi.video import encode_video, montage_video, process_video, read_video


def test_archive_path_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../outside.txt", "no")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, tmp_path / "data")
    assert not (tmp_path / "outside.txt").exists()


def test_evaluation_results_and_reproducibility_metadata(tmp_path):
    manifest = prepare_synthetic(tmp_path / "data")
    data, _ = load_manifest(manifest)
    results = tmp_path / "results"
    summary = evaluate(manifest, [Blending()], results, warmup=1, repeats=1)
    assert summary["sample_count"] == len(data["samples"])
    assert summary["protocol"]["resize"] is False
    assert summary["methods"][0]["psnr_db"] > 10
    assert len(json.loads((results / "per_sample.json").read_text())) == 3
    assert (results / "per_sample.csv").is_file()
    assert (results / "quality_latency.png").is_file()
    with pytest.raises(FileExistsError):
        evaluate(manifest, [Blending()], results)


def test_video_x2_frame_order_duration_and_export(tmp_path):
    first = np.full((32, 48, 3), 0.1, np.float32)
    middle = np.full_like(first, 0.5)
    last = np.full_like(first, 0.9)
    source, output = tmp_path / "input.mp4", tmp_path / "output.mp4"
    encode_video([first, middle, last], source, 3)
    metadata = process_video(source, Blending(), output)
    decoded, fps = read_video(output)
    assert len(decoded) == 6 and fps == pytest.approx(6)
    assert len(decoded) / fps == pytest.approx(1)
    assert metadata["generated_frames"] == 2
    means = [frame.mean() / 255 for frame in decoded]
    np.testing.assert_allclose(means, [0.1, 0.3, 0.5, 0.7, 0.9, 0.9], atol=0.03)
    assert (tmp_path / "output.json").is_file()
    # An explicitly natural clip must not receive a synthetic demo label.
    source.with_suffix(".json").write_text(json.dumps({"synthetic": False}))
    montage = tmp_path / "comparison.mp4"
    montage_video(source, output, montage)
    assert json.loads(montage.with_suffix(".json").read_text())["synthetic"] is False
    with pytest.raises(ValueError, match="differ"):
        process_video(source, Blending(), source)
    with pytest.raises(ValueError, match="exceeds"):
        read_video(source, max_seconds=0.2)


def test_gradio_builds_valid_api():
    pytest.importorskip("gradio")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import gradio as gr
    from vfi.app import build_app

    demo = build_app()
    assert len(demo.config["components"]) >= 8
    assert demo.get_api_info()["named_endpoints"]
    app = gr.mount_gradio_app(FastAPI(), demo, path="/")
    with TestClient(app) as client:
        response = client.get("/config")
        assert response.status_code == 200
        assert "Video frame interpolation" in response.text
