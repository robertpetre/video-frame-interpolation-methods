"""Command-line entry points shared by local runs and the Colab notebook."""

import argparse
import json
import sys

from .io import json_safe
from .methods import METHOD_NAMES, make_method


def method_options(parser):
    parser.add_argument("--rife-repo", default="external/RIFE")
    parser.add_argument("--weights", default="weights/rife/flownet.pkl")
    parser.add_argument("--amt-repo", default="external/AMT")
    parser.add_argument("--amt-weights", default="weights/amt/amt-s.pth")
    parser.add_argument("--metric-cache", default="weights/torch/hub")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads (default: 2)")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Video frame interpolation · Milestone 3")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare Middlebury, a Vimeo90K test subset or synthetic data")
    prepare.add_argument("dataset", choices=["middlebury", "vimeo90k", "synthetic"])
    prepare.add_argument("--root")
    prepare.add_argument("--count", type=int, default=200, help="Vimeo90K test triplets (default: 200)")
    prepare.add_argument("--seed", type=int, default=2026, help="Vimeo90K subset seed (default: 2026)")
    setup = commands.add_parser("setup-rife", help="Download pinned source and paper checkpoint")
    method_options(setup)
    setup_amt = commands.add_parser("setup-amt", help="Download pinned AMT-S source and weights")
    method_options(setup_amt)
    setup_lpips = commands.add_parser("setup-lpips", help="Download pretrained LPIPS AlexNet backbone")
    method_options(setup_lpips)
    evaluation = commands.add_parser("evaluate", help="Evaluate the same methods on fixed triplets")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--methods", nargs="+", choices=METHOD_NAMES,
                            default=list(METHOD_NAMES))
    evaluation.add_argument("--output", default="results/middlebury_m3")
    evaluation.add_argument("--warmup", type=int, default=1)
    evaluation.add_argument("--repeats", type=int, default=3)
    evaluation.add_argument("--lpips", action="store_true", help="Also compute pretrained LPIPS-AlexNet")
    method_options(evaluation)
    video = commands.add_parser("video", help="Interpolate a short CFR video x2")
    video.add_argument("input")
    video.add_argument("--method", choices=METHOD_NAMES, default="blending")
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
            if args.dataset == "vimeo90k":
                from .vimeo import prepare_vimeo
                print(prepare_vimeo(args.root or "data/vimeo90k", args.count, args.seed))
            else:
                from .data import prepare_middlebury, prepare_synthetic
                function = prepare_middlebury if args.dataset == "middlebury" else prepare_synthetic
                print(function(args.root) if args.root else function())
        elif args.command == "setup-rife":
            from .setup import setup_rife
            print(json.dumps(setup_rife(args.rife_repo, args.weights), indent=2))
        elif args.command == "setup-amt":
            from .setup import setup_amt
            print(json.dumps(setup_amt(args.amt_repo, args.amt_weights), indent=2))
        elif args.command == "setup-lpips":
            from .setup import setup_lpips
            print(json.dumps(setup_lpips(args.metric_cache), indent=2))
        elif args.command == "evaluate":
            from .evaluate import evaluate
            methods = [make_method(name, repo=args.rife_repo, weights=args.weights,
                                   device=args.device, amt_repo=args.amt_repo,
                                   amt_weights=args.amt_weights) for name in args.methods]
            from .metrics import LPIPSMetric
            metric = LPIPSMetric(args.device, args.metric_cache) if args.lpips else None
            print(json.dumps(json_safe(evaluate(args.manifest, methods, args.output,
                                                args.warmup, args.repeats, metric)), indent=2))
        elif args.command == "video":
            from .video import process_video
            method = make_method(args.method, repo=args.rife_repo, weights=args.weights,
                                 device=args.device, amt_repo=args.amt_repo, amt_weights=args.amt_weights)
            print(json.dumps(process_video(args.input, method, args.output), indent=2))
        elif args.command == "demo-video":
            from .video import make_demo_video
            print(make_demo_video(args.output))
        elif args.command == "montage":
            from .video import montage_video
            print(montage_video(args.input, args.result, args.output))
        elif args.command == "app":
            from .app import build_app
            build_app(args.rife_repo, args.weights, args.device, args.amt_repo,
                      args.amt_weights, args.metric_cache).launch(
                share=args.share, server_port=args.port, server_name="127.0.0.1")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
