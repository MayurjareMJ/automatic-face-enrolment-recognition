#config_loader.py
import yaml
from pathlib import Path
from types import SimpleNamespace


def load_config(config_path="config.yaml"):
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    if not isinstance(cfg, dict):
        raise ValueError("Invalid YAML configuration")

    app = cfg["application"]
    detection = cfg["detection"]
    recognition = cfg["recognition"]
    tracking = cfg["tracking"]
    hardware = cfg["hardware"]
    storage = cfg["storage"]
    video = cfg["video"]
    display = cfg["display"]
    logging = cfg["logging"]

    args = SimpleNamespace(
        # Application
        name=app["name"],
        mode=app["mode"],
        input=app["input"],
        output=app["output"],
        show_window=app["show_window"],
        show_fps=app["show_fps"],

        # Detection
        model=detection["model"],
        det_size=detection["det_size"],
        det_thresh=detection["det_thresh"],
        min_face_size=detection["min_face_size"],

        # Recognition
        match_threshold=recognition["match_threshold"],
        ambiguity_margin=recognition["ambiguity_margin"],
        update_margin=recognition["update_margin"],
        enroll_observations=recognition["enroll_observations"],
        max_samples=recognition["max_samples"],

        # Tracking
        max_age=tracking["max_age"],
        min_hits=tracking["min_hits"],
        embedding_gate=tracking["embedding_gate"],
        weak_embedding_gate=tracking["weak_embedding_gate"],
        iou_gate=tracking["iou_gate"],
        strong_iou_gate=tracking["strong_iou_gate"],
        max_motion_distance=tracking["max_motion_distance"],
        max_assignment_cost=tracking["max_assignment_cost"],
        embedding_alpha=tracking["embedding_alpha"],
        bbox_alpha=tracking["bbox_alpha"],
        velocity_alpha=tracking["velocity_alpha"],
        max_pending_embeddings=tracking["max_pending_embeddings"],

        # Hardware
        device=hardware["device"],
        cv_threads=hardware["cv_threads"],
        ram_gb=hardware["ram_gb"],

        # Storage
        database=storage["database"],
        report=storage["report"],
        create_directories=storage["create_directories"],

        # Video
        max_frames=video["max_frames"],
        retry_interval=video["retry_interval"],
        codec=video["codec"],
        output_fps=video["output_fps"],

        # Display
        draw_bounding_boxes=display["draw_bounding_boxes"],
        draw_identity=display["draw_identity"],
        draw_track_id=display["draw_track_id"],
        draw_fps=display["draw_fps"],
        box_thickness=display["box_thickness"],
        font_scale=display["font_scale"],

        # Logging
        log_level=logging["level"],
        show_progress_every=logging["show_progress_every"],
        save_report=logging["save_report"],

        # Complete YAML
        config=cfg
    )

    return args
