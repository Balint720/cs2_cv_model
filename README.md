# Training

Edit `TRAINING_CONFIG` in `src/cs2_yolo_model/config.py` to change the model,
dataset, epoch count, random seed, or dataset proportions. The default uses 80%
of the images for training and 20% for validation. A seeded split is written to
a temporary manifest for each run; the source dataset is left unchanged.

The training and validation fractions must each be greater than 0 and at most 1,
and their sum cannot exceed 1. Any remaining images are not used in that run.