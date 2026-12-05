from ultralytics import YOLO

def validation() -> None:
    model = YOLO("runs/detect/train-2/weights/best.pt")
    results = model.predict(
        source="training/images",
        save=True,
        imgsz=1280,
        project="runs/inspect",
        name="annotated",
    )


if __name__ == "__main__":
    validation()