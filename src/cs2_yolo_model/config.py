from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainingConfig:
    model_path: Path = PROJECT_ROOT / "model/yolo26n.pt"
    dataset_path: Path = PROJECT_ROOT / "model/cs2-gameplay-images.ndjson"
    epochs: int = 100
    train_fraction: float = 0.8
    validation_fraction: float = 0.2
    seed: int = 42

    def __post_init__(self) -> None:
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
