from pathlib import Path
import sys
import json
import time
import os

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Sampler
from tqdm.auto import tqdm

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.dataset import (
    DISEASE_LABELS,
    load_metadata,
    create_data_splits,
    ChestXrayDataset,
    get_transforms,
)
from src.model import build_model

# --------------------------------------------------
# DATASET PATHS: LOCAL OR KAGGLE
# --------------------------------------------------

KAGGLE_DATASET_DIR = Path(
    "/kaggle/input/datasets/nih-chest-xrays/data"
)

if KAGGLE_DATASET_DIR.exists():
    print("Kaggle dataset detected.")
    DATASET_DIR = KAGGLE_DATASET_DIR
    CSV_PATH = DATASET_DIR / "Data_Entry_2017.csv"
    TRAIN_VAL_PATH = DATASET_DIR / "train_val_list.txt"
    TEST_PATH = DATASET_DIR / "test_list.txt"
    IMAGE_DIR = DATASET_DIR
else:
    print("Using local dataset.")
    METADATA_DIR = PROJECT_DIR / "data" / "metadata"
    CSV_PATH = METADATA_DIR / "Data_Entry_2017_v2020.csv"
    TRAIN_VAL_PATH = METADATA_DIR / "train_val_list.txt"
    TEST_PATH = METADATA_DIR / "test_list.txt"
    IMAGE_DIR = PROJECT_DIR / "data" / "images" / "images"

MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results" / "metrics"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

LATEST_CHECKPOINT = MODEL_DIR / "latest_checkpoint.pth"
BEST_MODEL = MODEL_DIR / "best_model.pth"
HISTORY_PATH = RESULT_DIR / "training_history.json"

# --------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
CHECKPOINT_EVERY = 200
MAX_POS_WEIGHT = 20.0
NUM_WORKERS = 2
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

print("=" * 55)
print("TRUSTX MED - DENSENET121 TRAINING")
print("=" * 55)
print("Project:", PROJECT_DIR)
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: No GPU detected. Training on CPU.")

# --------------------------------------------------
# CHECK REQUIRED FILES
# --------------------------------------------------

for required_path in (CSV_PATH, TRAIN_VAL_PATH, TEST_PATH):
    if not required_path.exists():
        raise FileNotFoundError(f"Required file missing: {required_path}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading metadata...")
df = load_metadata(CSV_PATH)

train_df, val_df, test_df = create_data_splits(
    df,
    TRAIN_VAL_PATH,
    TEST_PATH,
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Test images:", len(test_df))
print("Disease classes:", len(DISEASE_LABELS))

transform = get_transforms()

train_dataset = ChestXrayDataset(
    train_df,
    IMAGE_DIR,
    transform=transform,
)
val_dataset = ChestXrayDataset(
    val_df,
    IMAGE_DIR,
    transform=transform,
)

# --------------------------------------------------
# REPRODUCIBLE EPOCH SAMPLER
# --------------------------------------------------

class ResumableRandomSampler(Sampler):
    """
    Creates a deterministic shuffled order for each epoch.
    A resumed run can skip batches already completed.
    """

    def __init__(self, data_source, seed):
        self.data_source = data_source
        self.seed = seed
        self.epoch = 0
        self.start_index = 0

    def set_epoch(self, epoch, start_index=0):
        self.epoch = int(epoch)
        self.start_index = int(start_index)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.data_source), generator=generator)
        return iter(indices[self.start_index:].tolist())

    def __len__(self):
        return max(0, len(self.data_source) - self.start_index)


train_sampler = ResumableRandomSampler(train_dataset, RANDOM_SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=train_sampler,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    persistent_workers=NUM_WORKERS > 0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    persistent_workers=NUM_WORKERS > 0,
)

print("Training batches per epoch:", len(train_loader))
print("Validation batches:", len(val_loader))

# --------------------------------------------------
# CALCULATE CLASS WEIGHTS
# --------------------------------------------------

print("\nCalculating class weights...")
label_matrix = np.stack(train_df["encoded_labels"].values)
positive_counts = label_matrix.sum(axis=0)
negative_counts = len(label_matrix) - positive_counts

positive_weights = negative_counts / np.maximum(positive_counts, 1)
positive_weights = np.clip(positive_weights, 1.0, MAX_POS_WEIGHT)

pos_weight = torch.tensor(
    positive_weights,
    dtype=torch.float32,
    device=DEVICE,
)

print("\nPositive samples per disease:")
for disease, count in zip(DISEASE_LABELS, positive_counts):
    print(f"{disease}: {int(count)}")

# --------------------------------------------------
# MODEL AND OPTIMIZER
# --------------------------------------------------

print("\nBuilding DenseNet121...")
model = build_model(
    num_classes=len(DISEASE_LABELS),
    pretrained=True,
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

# --------------------------------------------------
# CHECKPOINT UTILITIES
# --------------------------------------------------

def save_checkpoint(path, checkpoint):
    """Write atomically so an interrupted write won't corrupt the prior file."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def make_checkpoint(
    epoch,
    next_batch,
    running_loss,
    batches_completed,
    best_val_loss,
    history,
):
    return {
        "epoch": int(epoch),  # zero-based current epoch
        "next_batch": int(next_batch),
        "running_loss": float(running_loss),
        "batches_completed": int(batches_completed),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": float(best_val_loss),
        "history": history,
        "disease_labels": list(DISEASE_LABELS),
        "random_seed": RANDOM_SEED,
        "batch_size": BATCH_SIZE,
    }


# --------------------------------------------------
# RESUME TRAINING
# --------------------------------------------------

start_epoch = 0
resume_batch = 0
resume_running_loss = 0.0
resume_batches_completed = 0
best_val_loss = float("inf")
history = []

if LATEST_CHECKPOINT.exists():
    print("\nRecovery checkpoint found. Restoring training state...")
    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    if checkpoint.get("disease_labels") != list(DISEASE_LABELS):
        raise ValueError("Checkpoint disease labels do not match current labels.")

    if checkpoint.get("batch_size") != BATCH_SIZE:
        raise ValueError(
            "Checkpoint batch size differs from this run. "
            "Keep BATCH_SIZE unchanged when resuming."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])

    start_epoch = int(checkpoint["epoch"])
    resume_batch = int(checkpoint.get("next_batch", 0))
    resume_running_loss = float(checkpoint.get("running_loss", 0.0))
    resume_batches_completed = int(checkpoint.get("batches_completed", 0))
    best_val_loss = float(checkpoint["best_val_loss"])
    history = checkpoint["history"]

    print(f"Resume epoch: {start_epoch + 1}")
    print(f"Resume after batch: {resume_batch}")
else:
    print("\nStarting training from scratch.")

# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_one_epoch(epoch, first_batch=0, prior_running_loss=0.0):
    model.train()

    # The sampler start index is in samples, not batches.
    samples_to_skip = first_batch * BATCH_SIZE
    train_sampler.set_epoch(epoch, start_index=samples_to_skip)

    running_loss = float(prior_running_loss)
    batches_completed = first_batch
    remaining_batches = len(train_loader)

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS} - Training",
        unit="batch",
        initial=first_batch,
        total=(len(train_dataset) + BATCH_SIZE - 1) // BATCH_SIZE,
    )

    for images, labels in progress:
        images = images.to(DEVICE, non_blocking=USE_AMP)
        labels = labels.to(DEVICE, non_blocking=USE_AMP)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        batches_completed += 1

        average_loss = running_loss / batches_completed
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            avg_loss=f"{average_loss:.4f}",
        )

        if batches_completed % CHECKPOINT_EVERY == 0:
            save_checkpoint(
                LATEST_CHECKPOINT,
                make_checkpoint(
                    epoch,
                    batches_completed,
                    running_loss,
                    batches_completed,
                    best_val_loss,
                    history,
                ),
            )
            progress.write(
                f"Recovery checkpoint saved at batch {batches_completed}"
            )

    progress.close()
    return running_loss / batches_completed


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def validate():
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        progress = tqdm(val_loader, desc="Validation", unit="batch")
        for images, labels in progress:
            images = images.to(DEVICE, non_blocking=USE_AMP)
            labels = labels.to(DEVICE, non_blocking=USE_AMP)

            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / len(val_loader)


# --------------------------------------------------
# MAIN TRAINING LOOP
# --------------------------------------------------

if start_epoch >= EPOCHS:
    print("\nTraining has already reached the configured epoch count.")
else:
    for epoch in range(start_epoch, EPOCHS):
        epoch_start = time.time()

        print(f"\n{'=' * 55}")
        print(f"STARTING EPOCH {epoch + 1}/{EPOCHS}")
        print(f"{'=' * 55}")

        first_batch = resume_batch if epoch == start_epoch else 0
        prior_loss = resume_running_loss if epoch == start_epoch else 0.0

        train_loss = train_one_epoch(
            epoch,
            first_batch=first_batch,
            prior_running_loss=prior_loss,
        )

        val_loss = validate()
        epoch_time = time.time() - epoch_start

        history.append({
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "time_seconds": float(epoch_time),
        })

        print(f"\nEpoch {epoch + 1} completed.")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Time: {epoch_time / 60:.1f} minutes")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                BEST_MODEL,
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "val_loss": float(val_loss),
                    "disease_labels": list(DISEASE_LABELS),
                },
            )
            print("New best model saved.")

        # Save completed epoch; next run starts at the next epoch.
        save_checkpoint(
            LATEST_CHECKPOINT,
            make_checkpoint(
                epoch + 1,
                0,
                0.0,
                0,
                best_val_loss,
                history,
            ),
        )

        with open(HISTORY_PATH, "w", encoding="utf-8") as file:
            json.dump(history, file, indent=4)

        print("Recovery checkpoint saved.")
        print("Training history saved.")

        # Clear resume-only state after first resumed epoch.
        resume_batch = 0
        resume_running_loss = 0.0

    print("\nTraining finished.")
    print("Best validation loss:", best_val_loss)
    print("Best model:", BEST_MODEL)
    print("Latest checkpoint:", LATEST_CHECKPOINT)
    print("History:", HISTORY_PATH)
