from sklearn.model_selection import GroupShuffleSplit
# NIH ChestX-ray14 disease labels
# The order must remain consistent across training and prediction.

DISEASE_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

NUM_CLASSES = len(DISEASE_LABELS)

print("Number of disease classes:", NUM_CLASSES)

import numpy as np
import torch

def encode_labels(finding_string):
    """
    Convert NIH ChestX-ray14 finding labels into a
    14-element multi-label binary vector.
    """

    # Start with all 14 labels set to zero.
    encoded = np.zeros(NUM_CLASSES, dtype=np.float32)

    # Handle missing or empty labels.
    if not isinstance(finding_string, str) or not finding_string.strip():
        return encoded

    # Split labels separated by '|'.
    findings = finding_string.split("|")

    # Set the corresponding disease positions to 1.
    for finding in findings:
        finding = finding.strip()

        if finding in DISEASE_LABELS:
            index = DISEASE_LABELS.index(finding)
            encoded[index] = 1.0

    return encoded

import pandas as pd
from pathlib import Path


def load_metadata(csv_path):
    """
    Load NIH ChestX-ray14 metadata and encode its disease labels.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = ["Image Index", "Finding Labels", "Patient ID"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Required column missing: {column}")

    df["encoded_labels"] = df["Finding Labels"].apply(encode_labels)

    return df

from PIL import Image
from torch.utils.data import Dataset
   
class ChestXrayDataset(Dataset):
    """
    PyTorch Dataset supporting local and Kaggle NIH image folders.
    """

    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

        self.image_paths = {}

        # Find Kaggle's nested image folders.
        kaggle_folders = sorted(
            self.image_dir.glob("images_*/images")
        )

        if kaggle_folders:
            for folder in kaggle_folders:
                for image_path in folder.glob("*.png"):
                    self.image_paths[image_path.name] = image_path

        else:
            # Support a normal local image directory.
            for image_path in self.image_dir.glob("*.png"):
                self.image_paths[image_path.name] = image_path

        if not self.image_paths:
            raise FileNotFoundError(
                f"No PNG images found under {self.image_dir}"
            )

        print(
            f"Image index created: {len(self.image_paths):,} images"
        )

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        filename = row["Image Index"]

        if filename not in self.image_paths:
            raise FileNotFoundError(
                f"Image not found: {filename}"
            )

        image_path = self.image_paths[filename]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        labels = torch.tensor(
            row["encoded_labels"],
            dtype=torch.float32
        )

        return image, labels

from torchvision import transforms


def get_transforms():
    """
    Image preprocessing for DenseNet121.
    """

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return transform

def create_data_splits(df, train_val_path, test_path):
    """
    Create patient-separated training, validation and test sets.
    The official NIH test set remains untouched.
    """

    train_val_files = set(
        Path(train_val_path).read_text().splitlines()
    )

    test_files = set(
        Path(test_path).read_text().splitlines()
    )

    # Select images belonging to the official splits.
    train_val_df = df[df["Image Index"].isin(train_val_files)].copy()
    test_df = df[df["Image Index"].isin(test_files)].copy()

    # Verify that all listed images were found in the metadata.
    if len(train_val_df) != len(train_val_files):
        raise ValueError("Some train_val images are missing from metadata.")

    if len(test_df) != len(test_files):
        raise ValueError("Some test images are missing from metadata.")

    # Split train_val patients into training and validation groups.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=42
    )

    train_indices, val_indices = next(
        splitter.split(
            train_val_df,
            groups=train_val_df["Patient ID"]
        )
    )

    train_df = train_val_df.iloc[train_indices].copy()
    val_df = train_val_df.iloc[val_indices].copy()

    # Verify patient separation.
    train_patients = set(train_df["Patient ID"])
    val_patients = set(val_df["Patient ID"])
    test_patients = set(test_df["Patient ID"])

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    return train_df, val_df, test_df
