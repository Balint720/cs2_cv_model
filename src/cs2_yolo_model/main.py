import json
import random
import tempfile
from pathlib import Path

from ultralytics import YOLO

from config import TRAINING_CONFIG, TrainingConfig


def _create_training_manifest(config: TrainingConfig, output_path: Path) -> None:
    records = [
        json.loads(line)
        for line in config.dataset_path.read_text(encoding="utf-8").splitlines()
    ]
    image_records = [record for record in records if record.get("type") == "image"]
    metadata_records = [record for record in records if record.get("type") != "image"]

    if not image_records:
        raise ValueError(f"No image records found in {config.dataset_path}")

    random.Random(config.seed).shuffle(image_records)
    fraction_total = config.train_fraction + config.validation_fraction
    used_count = round(len(image_records) * fraction_total)
    train_count = round(used_count * config.train_fraction / fraction_total)
    validation_count = used_count - train_count
    if train_count == 0 or validation_count == 0:
        raise ValueError(
            "The configured fractions must include at least one training and "
            "one validation image"
        )

    for record in image_records[:train_count]:
        record["split"] = "train"
    for record in image_records[train_count : train_count + validation_count]:
        record["split"] = "val"

    with output_path.open("w", encoding="utf-8") as manifest:
        for record in (*metadata_records, *image_records):
            manifest.write(json.dumps(record) + "\n")


def main() -> None:
    with tempfile.NamedTemporaryFile(
        dir=TRAINING_CONFIG.dataset_path.parent, suffix=".ndjson", delete=False
    ) as temporary_manifest:
        dataset_path = Path(temporary_manifest.name)

    try:
        _create_training_manifest(TRAINING_CONFIG, dataset_path)

        model = YOLO(str(TRAINING_CONFIG.model_path))
        model.train(
            data=str(dataset_path),
            epochs=TRAINING_CONFIG.epochs,
            imgsz=TRAINING_CONFIG.imgsz,
            rect=TRAINING_CONFIG.rect,
            optimizer=TRAINING_CONFIG.optimizer,
            mosaic=TRAINING_CONFIG.mosaic,
            scale=TRAINING_CONFIG.scale,
            fliplr=TRAINING_CONFIG.fliplr,
            close_mosaic=TRAINING_CONFIG.close_mosaic,
            seed=TRAINING_CONFIG.seed,
        )
    finally:
        dataset_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()