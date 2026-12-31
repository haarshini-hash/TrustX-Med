
from pathlib import Path
import sys
import json
import time
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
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

CSV_PATH = METADATA_DIR / "Data_Entry_2017_v2020.csv"
TRAIN_VAL_PATH = METADATA_DIR / "train_val_list.txt"
TEST_PATH = METADATA_DIR / "test_list.txt"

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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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

for path in [CSV_PATH, TRAIN_VAL_PATH, TEST_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image directory not found: {IMAGE_DIR}"
    )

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

# Test split is intentionally not used during training.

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

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

# --------------------------------------------------
# CALCULATE CLASS WEIGHTS
# --------------------------------------------------

print("\nCalculating class weights...")

label_matrix = np.stack(
    train_df["encoded_labels"].values
)

positive_counts = label_matrix.sum(axis=0)
negative_counts = len(label_matrix) - positive_counts

positive_weights = negative_counts / np.maximum(
    positive_counts, 1
)

positive_weights = np.clip(
    positive_weights,
    1.0,
    MAX_POS_WEIGHT,
)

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

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP,
)

# --------------------------------------------------
# CHECKPOINT UTILITIES
# --------------------------------------------------

def save_checkpoint(path, checkpoint):
    """
    Save to a temporary file first, then replace
    the previous checkpoint.
    """

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)

    os.replace(temporary_path, path)


def make_checkpoint(epoch, batch_index, best_val_loss, history):
    return {
        "epoch": epoch,
        "batch_index": batch_index,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "history": history,
        "disease_labels": DISEASE_LABELS,
    }


# --------------------------------------------------
# RESUME TRAINING
# --------------------------------------------------

start_epoch = 0
best_val_loss = float("inf")
history = []

if LATEST_CHECKPOINT.exists():

    print("\nRecovery checkpoint found.")
    print("Restoring previous training state...")

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    if checkpoint["disease_labels"] != DISEASE_LABELS:
        raise ValueError(
            "Checkpoint disease labels do not match current labels."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    start_epoch = checkpoint["epoch"]
    best_val_loss = checkpoint["best_val_loss"]
    history = checkpoint["history"]

    print("Resuming at epoch:", start_epoch + 1)
    print(
        "The interrupted epoch will restart from its beginning."
    )

else:
    print("\nStarting training from scratch.")


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_one_epoch(epoch):

    model.train()

    running_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS} - Training",
        unit="batch",
    )

    for batch_index, (images, labels) in enumerate(progress):

        images = images.to(
            DEVICE,
            non_blocking=USE_AMP,
        )

        labels = labels.to(
            DEVICE,
            non_blocking=USE_AMP,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=USE_AMP,
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        average_loss = running_loss / (batch_index + 1)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            avg_loss=f"{average_loss:.4f}",
        )

        # Save a recovery checkpoint every 200 batches.
        if (batch_index + 1) % CHECKPOINT_EVERY == 0:

            save_checkpoint(
                LATEST_CHECKPOINT,
                make_checkpoint(
                    epoch,
                    batch_index + 1,
                    best_val_loss,
                    history,
                ),
            )

            progress.write(
                f"Recovery checkpoint saved at batch "
                f"{batch_index + 1}"
            )

    return running_loss / len(train_loader)


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def validate():

    model.eval()

    running_loss = 0.0

    with torch.no_grad():

        progress = tqdm(
            val_loader,
            desc="Validation",
            unit="batch",
        )

        for images, labels in progress:

            images = images.to(
                DEVICE,
                non_blocking=USE_AMP,
            )

            labels = labels.to(
                DEVICE,
                non_blocking=USE_AMP,
            )

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP,
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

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

        train_loss = train_one_epoch(epoch)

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

        # Save the best validation model.
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                BEST_MODEL,
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "val_loss": float(val_loss),
                    "disease_labels": DISEASE_LABELS,
                },
            )

            print("New best model saved.")

        # Save completed epoch state.
        save_checkpoint(
            LATEST_CHECKPOINT,
            make_checkpoint(
                epoch + 1,
                0,
                best_val_loss,
                history,
            ),
        )

        with open(HISTORY_PATH, "w") as file:
            json.dump(history, file, indent=4)

        print("Recovery checkpoint saved.")
        print("Training history saved.")

    print("\nTraining finished.")
    print("Best validation loss:", best_val_loss)
    print("Best model:", BEST_MODEL)
    print("Latest checkpoint:", LATEST_CHECKPOINT)
    print("History:", HISTORY_PATH)
