from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainingConfig:
    model_path: Path = PROJECT_ROOT / "model/yolo26n.pt"
    dataset_path: Path = PROJECT_ROOT / "model/cs2-gameplay-images-final.ndjson"
    epochs: int = 150
    imgsz: int = 1536
    rect: bool = False
    optimizer: str = "auto"
    mosaic: float = 0.0
    scale: tuple = (1.0, 2.0)
    fliplr: float = 0.5
    close_mosaic: int = 0
    train_fraction: float = 0.85
    validation_fraction: float = 0.15
    seed: int = 123
    validation_imgsz: int = 1536
    validation_batch: int = 16
    validation_quantize: int | None = 16
    save_validation_images: bool = True
    save_validation_videos: bool = True

    def __post_init__(self) -> None:
        if self.imgsz <= 0:
            raise ValueError("imgsz must be greater than 0")
        if self.validation_imgsz <= 0:
            raise ValueError("validation_imgsz must be greater than 0")
        if self.validation_batch <= 0:
            raise ValueError("validation_batch must be greater than 0")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("train_fraction must be greater than 0 and at most 1")
        if not 0 < self.validation_fraction <= 1:
            raise ValueError(
                "validation_fraction must be greater than 0 and at most 1"
            )
        if self.train_fraction + self.validation_fraction > 1:
            raise ValueError(
                "train_fraction and validation_fraction cannot total over 1"
            )


TRAINING_CONFIG = TrainingConfig()
