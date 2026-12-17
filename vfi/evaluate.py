"""Comparable, lossless-image quality metrics and synchronized adapter latency."""

import csv
import hashlib
import importlib.metadata
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .data import load_manifest
from .io import read_image, validate_pair, write_image, write_json


def quality(reference, prediction, perceptual=None):
    validate_pair(reference, prediction)
    psnr = float("inf") if np.array_equal(reference, prediction) else float(
        peak_signal_noise_ratio(reference, prediction, data_range=1.0))
    ssim = float(structural_similarity(reference, prediction, data_range=1.0, channel_axis=2,
                                      win_size=7, gaussian_weights=False,
                                      use_sample_covariance=True))
    scores = {"psnr_db": psnr, "ssim": ssim}
    if perceptual is not None:
        scores["lpips"] = perceptual(reference, prediction)
    return scores


def environment():
    versions = {}
    for name in ("numpy", "opencv-python-headless", "scikit-image", "torch", "gradio",
                 "matplotlib", "imageio-ffmpeg", "torchvision", "lpips"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    hardware = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True)
        hardware = result.stdout.strip() or hardware
        if hardware in {"arm", "arm64"}:
            # Keep only chip identification; do not record hardware serials/UUIDs.
            import json
            result = subprocess.run(["system_profiler", "SPHardwareDataType", "-json"],
                                    capture_output=True, text=True)
            if result.returncode == 0:
                try:
                    hardware = json.loads(result.stdout)["SPHardwareDataType"][0].get(
                        "chip_type", hardware)
                except (KeyError, IndexError, ValueError):
                    pass
    info = {"platform": platform.platform(), "machine": platform.machine(), "cpu": hardware,
            "python": platform.python_version(), "packages": versions,
            "opencv_threads": cv2.getNumThreads()}
    if "torch" in versions:
        import torch
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    return info


def plot_results(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = summary["methods"]
    metric_keys = [("psnr_db", "PSNR ↑ (dB)"), ("ssim", "SSIM ↑")]
    if "lpips" in methods[0]:
        metric_keys.append(("lpips", "LPIPS ↓"))
    fig, axes = plt.subplots(1, len(metric_keys) + 1,
                             figsize=(4.4 * (len(metric_keys) + 1), 3.8),
                             constrained_layout=True)
    colors = ["#14b8a6", "#f59e0b", "#6366f1", "#ec4899"]
    names = [f"{item['name']}\n({item['device']})" for item in methods]
    for axis, (key, title) in zip(axes, metric_keys):
        values = [item[key] for item in methods]
        finite = [v if np.isfinite(v) else 0 for v in values]
        axis.bar(names, finite, color=colors[:len(names)])
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
        for i, value in enumerate(values):
            axis.annotate(f"{value:.3f}", (i, finite[i]), xytext=(0, 4),
                          textcoords="offset points", ha="center", fontsize=9)
    for i, item in enumerate(methods):
        axes[-1].scatter(item["mean_latency_ms"], item["psnr_db"], s=90, color=colors[i])
        axes[-1].annotate(names[i].replace("\n", " "),
                         (item["mean_latency_ms"], item["psnr_db"]),
                         xytext=(4, 5), textcoords="offset points", fontsize=8)
    axes[-1].set(xlabel="Mean latency (ms) ↓", ylabel="PSNR (dB) ↑",
                title="Quality / latency", xscale="log")
    axes[-1].grid(alpha=0.15)
    fig.suptitle(f"{summary['dataset']} · {summary['sample_count']} samples · measured results")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def evaluate(manifest_path, methods, output="results/middlebury_m3", warmup=1, repeats=3,
             perceptual=None):
    if warmup < 1 or repeats < 1:
        raise ValueError("Use at least one warmup and one measured repeat.")
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if len({m.name for m in methods}) != len(methods) or not methods:
        raise ValueError("Select distinct methods for evaluation.")
    manifest, root = load_manifest(manifest_path)
    if (output / "summary.json").exists():
        raise FileExistsError(f"Results already exist in {output}; choose a new --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    # 0 disables parallel regions on both GCD (macOS) and Linux backends.
    cv2.setNumThreads(0)
    start = time.perf_counter()
    rows, summaries = [], []
    for method in methods:
        latencies, method_rows = [], []
        for sample in manifest["samples"]:
            frame0, frame1 = (read_image(root / sample[k]) for k in ("frame0", "frame1"))
            # No reference is passed to, or loaded by, the interpolator.
            for _ in range(warmup):
                method.interpolate(frame0, frame1)
            for _ in range(repeats):
                method.synchronize()
                tick = time.perf_counter()
                prediction = method.interpolate(frame0, frame1)
                method.synchronize()
                latencies.append((time.perf_counter() - tick) * 1000)
            reference = read_image(root / sample["reference"])
            scores = quality(reference, prediction, perceptual)
            item = {"sample": sample["id"], "method": method.name, "device": method.device,
                    "height": frame0.shape[0], "width": frame0.shape[1], **scores,
                    "mean_latency_ms": float(np.mean(latencies[-repeats:])),
                    "latencies_ms": latencies[-repeats:]}
            rows.append(item)
            method_rows.append(item)
            write_image(output / "predictions" / method.name / f"{sample['id']}.png", prediction)
            print(f"{method.name:8s} {sample['id']:15s} PSNR={scores['psnr_db']:.3f} "
                  f"SSIM={scores['ssim']:.4f} {item['mean_latency_ms']:.1f} ms", flush=True)
        perceptual_summary = ({"lpips": float(np.mean([r["lpips"] for r in method_rows]))}
                              if perceptual is not None else {})
        summaries.append({**method.metadata(), **perceptual_summary, "psnr_db": float(np.mean(
            [r["psnr_db"] for r in method_rows])), "ssim": float(np.mean(
            [r["ssim"] for r in method_rows])), "mean_latency_ms": float(np.mean(latencies)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "generated_frames_per_second": float(1000 / np.mean(latencies))})
    summary = {"dataset": manifest["dataset"], "sample_count": len(manifest["samples"]),
               "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
               "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
               "protocol": {"timestep": 0.5, "resize": False, "color": "RGB", "data_range": 1.0,
                            "ssim": "skimage; window=7, uniform, sample covariance, channel_axis=2",
                            "quality": "float32 predictions before PNG/video quantization",
                            "aggregation": "arithmetic mean of per-sample metrics",
                            "lpips": perceptual.metadata() if perceptual is not None else None,
                            "latency": "adapter wall time incl. validation, padding and CPU/GPU transfer; excludes disk I/O, metrics and model loading",
                            "warmup_per_sample": warmup, "repeats_per_sample": repeats,
                            "precision": "float32", "scene_cut_handling": "none"},
               "evaluation_wall_seconds": time.perf_counter() - start, "methods": summaries}
    write_json(output / "summary.json", summary)
    write_json(output / "per_sample.json", rows)
    write_json(output / "manifest.json", manifest)
    fields = [key for key in rows[0] if key != "latencies_ms"]
    with (output / "per_sample.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in rows)
    visual_examples(manifest, root, methods, output)
    plot_results(summary, output / "quality_latency.png")
    return summary


def visual_examples(manifest, root, methods, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = set(manifest.get("visual_examples", [r["id"] for r in manifest["samples"][:3]]))
    for sample in manifest["samples"]:
        if sample["id"] not in selected:
            continue
        frames = [read_image(root / sample["frame0"]), read_image(root / sample["reference"])]
        titles = ["Input I₀", "Reference I½"]
        for method in methods:
            frames.append(read_image(output / "predictions" / method.name / f"{sample['id']}.png"))
            titles.append(method.name)
        frames.append(read_image(root / sample["frame1"]))
        titles.append("Input I₁")
        fig, axes = plt.subplots(2, len(frames), figsize=(16, 5), constrained_layout=True)
        x0, y0, x1, y1 = sample.get("roi", [0.35, 0.25, 0.65, 0.65])
        for column, (frame, title) in enumerate(zip(frames, titles)):
            height, width = frame.shape[:2]
            axes[0, column].imshow(frame)
            axes[0, column].set_title(title)
            axes[0, column].add_patch(plt.Rectangle((x0 * width, y0 * height),
                                      (x1 - x0) * width, (y1 - y0) * height,
                                      fill=False, edgecolor="#f59e0b", linewidth=1.5))
            axes[1, column].imshow(frame[int(y0 * height):int(y1 * height),
                                        int(x0 * width):int(x1 * width)])
            for row in range(2):
                axes[row, column].axis("off")
        fig.suptitle(f"{sample['id']} · ROI fixed before evaluation · PNG inspection")
        fig.savefig(output / f"comparison_{sample['id']}.png", dpi=140)
        plt.close(fig)
