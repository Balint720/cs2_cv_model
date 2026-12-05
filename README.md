# Training

Edit `TRAINING_CONFIG` in `src/cs2_yolo_model/config.py` to change the model,
dataset, epoch count, image size (`imgsz`), random seed, or dataset proportions.
A seeded split is written to a temporary manifest for each run; the source
dataset is left unchanged.

Detection-related training options include `optimizer`, `mosaic`, `scale`,
`fliplr`, and `close_mosaic`. The defaults preserve Ultralytics' current
augmentation defaults; adjust these one at a time and compare per-class
validation metrics, especially head recall.

The training and validation fractions must each be greater than 0 and at most 1,
and their sum cannot exceed 1. Any remaining images are not used in that run.
`imgsz` is passed to training and applies to both training and validation during
that run. The standalone prediction script uses `validation_imgsz`,
`validation_batch`, and `validation_quantize`; `validation_quantize=16` requests
FP16 inference, while `None` uses FP32. Batching can improve GPU throughput.
Set `save_validation_images` to `False` to skip saving annotated outputs when
they are not needed.