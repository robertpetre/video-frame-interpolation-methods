"""Command-line entry points shared by local runs and the Colab notebook."""

import argparse
import json
import sys

from .io import json_safe
from .methods import make_method


def method_options(parser):
    parser.add_argument("--rife-repo", default="external/RIFE")
    parser.add_argument("--weights", default="weights/rife/flownet.pkl")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads (default: 2)")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Video frame interpolation · Milestone 2")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download Middlebury or generate synthetic test data")
    prepare.add_argument("dataset", choices=["middlebury", "synthetic"])
    prepare.add_argument("--root")
    setup = commands.add_parser("setup-rife", help="Download pinned source and paper checkpoint")
    method_options(setup)
    evaluation = commands.add_parser("evaluate", help="Evaluate the same methods on fixed triplets")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--methods", nargs="+", choices=["blending", "flow", "rife"],
                            default=["blending", "flow", "rife"])
    evaluation.add_argument("--output", default="results/middlebury")
    evaluation.add_argument("--warmup", type=int, default=1)
    evaluation.add_argument("--repeats", type=int, default=3)
    method_options(evaluation)
    video = commands.add_parser("video", help="Interpolate a short CFR video x2")
    video.add_argument("input")
    video.add_argument("--method", choices=["blending", "flow", "rife"], default="blending")
    video.add_argument("--output", default="outputs/interpolated.mp4")
    method_options(video)
    synthetic = commands.add_parser("demo-video", help="Create an explicitly synthetic input clip")
    synthetic.add_argument("--output", default="outputs/synthetic_input.mp4")
    montage = commands.add_parser("montage", help="Create the side-by-side backup demonstration")
    montage.add_argument("input")
    montage.add_argument("result")
    montage.add_argument("--output", default="outputs/demo_comparison.mp4")
    app = commands.add_parser("app", help="Launch Gradio locally (or explicitly share from Colab)")
    app.add_argument("--share", action="store_true")
    app.add_argument("--port", type=int, default=7860)
    method_options(app)
    args = parser.parse_args(argv)
    try:
        if hasattr(args, "threads"):
            if args.threads < 1:
                raise ValueError("--threads must be positive.")
            import cv2
            cv2.setNumThreads(0)
            try:
                import torch
                torch.set_num_threads(args.threads)
            except ImportError:
                pass
        if args.command == "prepare":
            from .data import prepare_middlebury, prepare_synthetic
            function = prepare_middlebury if args.dataset == "middlebury" else prepare_synthetic
            print(function(args.root) if args.root else function())
        elif args.command == "setup-rife":
            from .setup import setup_rife
            print(json.dumps(setup_rife(args.rife_repo, args.weights), indent=2))
        elif args.command == "evaluate":
            from .evaluate import evaluate
            methods = [make_method(name, repo=args.rife_repo, weights=args.weights,
                                   device=args.device) for name in args.methods]
            print(json.dumps(json_safe(evaluate(args.manifest, methods, args.output,
                                                args.warmup, args.repeats)), indent=2))
        elif args.command == "video":
            from .video import process_video
            method = make_method(args.method, repo=args.rife_repo, weights=args.weights,
                                 device=args.device)
            print(json.dumps(process_video(args.input, method, args.output), indent=2))
        elif args.command == "demo-video":
            from .video import make_demo_video
            print(make_demo_video(args.output))
        elif args.command == "montage":
            from .video import montage_video
            print(montage_video(args.input, args.result, args.output))
        elif args.command == "app":
            from .app import build_app
            build_app(args.rife_repo, args.weights, args.device).launch(
                share=args.share, server_port=args.port, server_name="127.0.0.1")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
