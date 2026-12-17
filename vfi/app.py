"""Small Gradio interface over the same video pipeline used by the CLI."""

import json
import tempfile
from pathlib import Path

from .comparison import (cleanup_comparison, generate_comparison, select_frame,
                         selected_frame_quality)
from .methods import METHOD_NAMES, make_method
from .video import process_video


def build_app(repo="external/RIFE", weights="weights/rife/flownet.pkl", device="auto",
              amt_repo="external/AMT", amt_weights="weights/amt/amt-s.pth",
              metric_cache="weights/torch/hub"):
    import cv2
    import gradio as gr

    cv2.setNumThreads(0)
    methods = {}
    perceptual_metric = None

    def get_method(name):
        if name not in methods:
            methods[name] = make_method(name, repo=repo, weights=weights, device=device,
                                        amt_repo=amt_repo, amt_weights=amt_weights)
        return methods[name]

    def run(video, method_name):
        if not video:
            raise gr.Error("Upload a video before processing.")
        try:
            get_method(method_name)
            folder = Path(tempfile.mkdtemp(prefix="vfi-demo-"))
            output = folder / f"{method_name}_x2.mp4"
            metadata = process_video(video, methods[method_name], output)
            metrics = {"Method": method_name, "Device": methods[method_name].device,
                       "Input FPS": metadata["input_fps"], "Output FPS": metadata["output_fps"],
                       "Mean latency (ms)": round(metadata["mean_interpolation_ms"], 2),
                       "Total time (s)": round(metadata["end_to_end_seconds"], 2)}
            return str(output), str(output), json.dumps(metrics, ensure_ascii=False, indent=2)
        except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def image_updates(state, pictures):
        names = state["method_names"] if state else []
        values = dict(zip(names, pictures))
        return [gr.update(value=values.get(name), visible=name in values) for name in METHOD_NAMES]

    def render(index, state, zoom):
        if not state:
            return (gr.update(), "Generate the comparison first.",
                    *image_updates(None, []), *quality_view(state, index))
        index, description, pictures = select_frame(state, index, zoom)
        return (gr.update(value=index), description,
                *image_updates(state, pictures), *quality_view(state, index))

    def quality_view(state, index):
        reference, rows, description = selected_frame_quality(state, index)
        return gr.update(value=reference, visible=reference is not None), rows, description

    def compare(video, previous, zoom, reference_mode, selected_methods, compute_lpips,
                progress=gr.Progress()):
        nonlocal perceptual_metric
        if not video:
            raise gr.Error("Upload a video before processing.")
        if not selected_methods or len(set(selected_methods)) < 2:
            raise gr.Error("Select at least two methods for comparison.")
        try:
            progress(0, desc="Loading selected methods…")
            selected = [get_method(name) for name in selected_methods]
            metric = None
            if compute_lpips and reference_mode:
                if perceptual_metric is None:
                    from .metrics import LPIPSMetric
                    perceptual_metric = LPIPSMetric(device=device, cache=metric_cache)
                metric = perceptual_metric
            state = generate_comparison(video, selected, progress,
                                        reference_stride=reference_mode, perceptual=metric)
            index, description, pictures = select_frame(state, 1, zoom)
            videos = [gr.update(value=state["videos"].get(name),
                                visible=name in state["method_names"]) for name in METHOD_NAMES]
            cleanup_comparison(previous)
            return (state, *videos, *image_updates(state, pictures),
                    gr.update(minimum=0, maximum=state["output_frames"] - 1,
                              value=index, step=1, interactive=True),
                    description, list(state["videos"].values()), state["metrics"],
                    *quality_view(state, index), state["playback_video"])
        except (ValueError, RuntimeError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def reset(state):
        cleanup_comparison(state)
        return (None, *[gr.update(value=None, visible=True) for _ in range(2 * len(METHOD_NAMES))],
                gr.update(minimum=0, maximum=1, value=0, interactive=False),
                "Generate a comparison for the uploaded video.", None, [],
                *quality_view(None, 0), None)

    def previous_frame(index, state, zoom):
        return render(index - 1, state, zoom)

    def next_frame(index, state, zoom):
        return render(index + 1, state, zoom)

    def next_generated(index, state, zoom):
        if not state:
            return render(index, state, zoom)
        target = int(index) + (1 if int(index) % 2 == 0 else 2)
        return render(min(target, state["output_frames"] - 3), state, zoom)

    with gr.Blocks(title="Video frame interpolation · M3", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Video frame interpolation ×2\nCompare blending, optical flow, RIFE and AMT-S on a short clip.")
        gr.Markdown("Upload a clip up to **5 seconds** long with a constant frame rate. "
                    "Larger clips are resized for the demo. Exported videos do not include audio.")
        video = gr.Video(label="Original video", sources=["upload"], height=250)
        with gr.Tab("Compare methods"):
            state = gr.State(None, time_to_live=3600, delete_callback=cleanup_comparison)
            reference_mode = gr.Radio(
                [("Interpolate uploaded video (no reference)", 0),
                 ("Evaluate: keep one in 2 original frames", 2),
                 ("Evaluate: keep one in 4 original frames", 4)],
                value=0, label="Reference evaluation",
                info="For PSNR, SSIM and LPIPS, upload the original higher-FPS video. "
                     "Evaluation modes withhold frames as references before interpolation.")
            selected_methods = gr.CheckboxGroup(list(METHOD_NAMES), value=list(METHOD_NAMES),
                                                label="Methods to compare (at least two)")
            compute_lpips = gr.Checkbox(value=True, label="Compute LPIPS (reference modes only)",
                                       info="Pretrained AlexNet perceptual distance; lower is better. "
                                            "Adds evaluation time, excluded from model latency.")
            compare_button = gr.Button("Generate selected methods", variant="primary")
            gr.Markdown("### Synchronized video playback\n"
                        "Press Play to watch the original source and all selected methods side by side. "
                        "Play, pause, seeking and replay apply to every panel together. "
                        "The original keeps its source frame rate; lower-FPS results repeat frames "
                        "to stay aligned. Use fullscreen for a larger view.")
            playback = gr.Video(label="Original + selected methods — synchronized playback",
                                interactive=False, loop=True, show_download_button=True)
            gr.Markdown("### Frame-by-frame comparison\n"
                        "The selector below updates all selected images together. "
                        "To inspect differences, look at frames marked **GENERATED**.")
            frame_index = gr.Slider(0, 1, value=0, step=1, interactive=False,
                                    label="Shared frame index (starting at 0)")
            with gr.Row():
                back = gr.Button("← Previous frame")
                forward = gr.Button("Next frame →")
                generated = gr.Button("Next generated frame →")
            frame_info = gr.Markdown("Generate a comparison for the uploaded video.")
            zoom = gr.Slider(1, 4, value=1, step=0.5, label="Shared zoom on the image center")
            with gr.Row():
                comparison_images = [gr.Image(label=label, type="numpy", format="png",
                                              interactive=False, height=360)
                                     for label in ("Blending — frame", "Optical flow — frame",
                                                   "RIFE — frame", "AMT-S — frame")]
            gr.Markdown("### Quality metrics for the selected frame")
            with gr.Row():
                reference_image = gr.Image(label="Reference — original source frame", type="numpy",
                                           format="png", interactive=False, height=230,
                                           visible=False, scale=1)
                quality_table = gr.Dataframe(headers=["Method", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓"],
                                             datatype=["str", "str", "str", "str"],
                                             interactive=False, scale=2)
            quality_info = gr.Markdown("Upload an original video and select an evaluation mode "
                                      "to compare against withheld reference frames.")
            with gr.Accordion("Full videos and downloads", open=False):
                gr.Markdown("Download each method separately below. "
                            "For synchronized playback use the combined video above. "
                            "Use the selector and the images above to compare "
                            "the exact same frame.")
                with gr.Row():
                    comparison_videos = [gr.Video(label=label, interactive=False, height=200)
                                         for label in ("Blending ×2", "Optical flow ×2", "RIFE ×2", "AMT-S ×2")]
                comparison_download = gr.Files(label="Download ×2 videos")
            performance = gr.Dataframe(headers=["Method", "Device", "Mean latency (ms)"],
                                       datatype=["str", "str", "number"], interactive=False)
            comparison_outputs = [state, *comparison_videos, *comparison_images, frame_index,
                                  frame_info, comparison_download, performance,
                                  reference_image, quality_table, quality_info, playback]
            compare_button.click(compare, [video, state, zoom, reference_mode, selected_methods,
                                           compute_lpips], comparison_outputs,
                                 concurrency_id="inference", api_name="compare")
            frame_outputs = [frame_index, frame_info, *comparison_images,
                             reference_image, quality_table, quality_info]
            frame_inputs = [frame_index, state, zoom]
            frame_index.input(render, frame_inputs, frame_outputs, trigger_mode="always_last",
                              api_name="inspect_frame")
            zoom.release(render, frame_inputs, frame_outputs, trigger_mode="always_last",
                         api_name=False)
            back.click(previous_frame, frame_inputs, frame_outputs, api_name=False)
            forward.click(next_frame, frame_inputs, frame_outputs, api_name=False)
            generated.click(next_generated, frame_inputs, frame_outputs, api_name=False)
            video.change(reset, [state], comparison_outputs, concurrency_id="inference",
                         api_name=False)
            reference_mode.change(reset, [state], comparison_outputs, concurrency_id="inference",
                                  api_name=False)
            selected_methods.change(reset, [state], comparison_outputs,
                                    concurrency_id="inference", api_name=False)
            compute_lpips.change(reset, [state], comparison_outputs,
                                 concurrency_id="inference", api_name=False)
        with gr.Tab("Single method"):
            result = gr.Video(label="Result ×2", interactive=False)
            method = gr.Dropdown(list(METHOD_NAMES), value="blending", label="Method")
            run_button = gr.Button("Generate intermediate frames", variant="primary")
            download = gr.File(label="Download MP4")
            info = gr.Textbox(label="Performance", lines=8)
            run_button.click(run, [video, method], [result, download, info],
                             concurrency_id="inference", api_name="run")
        gr.Markdown("PSNR, SSIM and LPIPS require an original reference frame. They are available "
                    "in reference evaluation mode and in the benchmark.")
    return app.queue(default_concurrency_limit=1, max_size=4)
