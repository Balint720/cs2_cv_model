from ultralytics import YOLO
from ultralytics.engine.results import Results
from config import PROJECT_ROOT, TRAINING_CONFIG


def validate_img() -> None:
    model = YOLO(str(PROJECT_ROOT / "runs/detect/train-3/weights/best.pt"))
    results = model.predict(
        source=str(PROJECT_ROOT / "training/images/mirage"),
        save=TRAINING_CONFIG.save_validation_images,
        imgsz=TRAINING_CONFIG.validation_imgsz,
        batch=TRAINING_CONFIG.validation_batch,
        quantize=TRAINING_CONFIG.validation_quantize,
        project=str(PROJECT_ROOT / "runs/inspect"),
        name="annotated",
    )


def validate_video() -> None:
    model = YOLO(str(PROJECT_ROOT / "runs/detect/train-3/weights/best.pt"))
    results = model.predict(
        source=str(PROJECT_ROOT / "training/videos/cache.mp4"),
        save=TRAINING_CONFIG.save_validation_videos,
        imgsz=TRAINING_CONFIG.validation_imgsz,
        batch=1,
        stream=True,
        quantize=TRAINING_CONFIG.validation_quantize,
        project=str(PROJECT_ROOT / "runs/inspect-video"),
        name="video-run",
        conf=0.4
    )

    for frame_number, result in enumerate(results, start=1):
        if result is Results:
            preprocess = result.speed["preprocess"]
            inference = result.speed["inference"]
            postprocess = result.speed["postprocess"]
            total = preprocess + inference + postprocess
            print(
                f"Frame {frame_number}: {total:.1f} ms/image "
                f"(preprocess {preprocess:.1f}, inference {inference:.1f}, "
                f"postprocess {postprocess:.1f})"
            )


if __name__ == "__main__":
    # validate_img()
    validate_video()