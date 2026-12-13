import argparse
from pathlib import Path

from src.config_loader import load_config
from src.video_processor import process_video
from src.live_inference import run_live


def parse_args():
    parser = argparse.ArgumentParser(
        description="Automatic face enrolment and re-identification"
    )
    parser.add_argument("--config", default="config.yaml")

    # Everything below is optional CLI overrides on top of config.yaml
    parser.add_argument("--input", default=None,
                        help="Video path, webcam index, or RTSP URL")
    parser.add_argument("--output", default=None)
    parser.add_argument("--database", default=None)
    parser.add_argument("--report", default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument("--det-size", type=int, default=None)
    parser.add_argument("--det-thresh", type=float, default=None)
    parser.add_argument("--match-threshold", type=float, default=None)
    parser.add_argument("--enroll-observations", type=int, default=None)
    parser.add_argument("--max-age", type=int, default=None)
    parser.add_argument("--cv-threads", type=int, default=None)
    parser.add_argument("--ram-gb", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=None)

    return parser.parse_args()


def merge_config_and_cli(cfg, cli):
    """CLI values win over YAML values when explicitly provided."""
    for key, value in vars(cli).items():
        if key == "config":
            continue
        if value is not None:
            setattr(cfg, key, value)
    return cfg


def detect_input_type(input_source):
    input_source = str(input_source).strip()
    if input_source.isdigit():
        return "live"
    if input_source.lower().startswith(("rtsp://", "rtsps://")):
        return "live"
    return "video"


def main():
    cli = parse_args()

    if not Path(cli.config).exists():
        raise FileNotFoundError(f"Config file not found: {cli.config}")

    cfg = load_config(cli.config)
    args = merge_config_and_cli(cfg, cli)

    input_type = detect_input_type(args.input)

    if input_type == "live":
        print(f"Starting live face recognition: {args.input}")
        run_live(args)
    else:
        print(f"Processing video file: {args.input}")
        process_video(args)


if __name__ == "__main__":
    main()