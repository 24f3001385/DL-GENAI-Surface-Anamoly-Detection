"""Preprocessing and datasets from final notebook (40) and Exp11 (28)."""
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from .config import H, W, DEFECTS, SEED, COMMON_PATH
from .rle_utils import rle_decode

def combo_label(row):
    present = [d.replace("defect_", "") for d in DEFECTS
               if isinstance(row[d], str) and row[d].strip()]
    return "+".join(present) if present else "clean"

def load_training_split(common_path=COMMON_PATH):
    """Original 80/20 stratification by defect combination (seed 42)."""
    train_long = pd.read_csv(common_path / "train.csv")
    image_df = (train_long.pivot(index="image_id", columns="defect_type", values="mask_rle")
                .reindex(columns=DEFECTS).reset_index())
    image_df["combo"] = image_df.apply(combo_label, axis=1)
    combo_counts = image_df["combo"].value_counts()
    image_df["combo"] = image_df["combo"].where(image_df["combo"].map(combo_counts) >= 50, "other")
    train_meta, val_meta = train_test_split(image_df, test_size=0.2, stratify=image_df["combo"], random_state=SEED)
    return train_meta.reset_index(drop=True), val_meta.reset_index(drop=True)

def load_gray_u8(path):
    return np.asarray(
        Image.open(path).convert("L").resize((W, H)),
        dtype=np.uint8
    )

def gray_norm(gray_u8):
    x = gray_u8.astype(np.float32) / 255.0
    return (x - 0.5) / 0.5

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
PERCENTILE_LOW, PERCENTILE_HIGH = 1.0, 99.0
HIGHPASS_SIGMA, ZSCORE_EPS = 9.0, 1e-6
_CLAHE = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)

def percentile_stretch_u8(gray_u8, low=PERCENTILE_LOW, high=PERCENTILE_HIGH):
    x = gray_u8.astype(np.float32)
    lo, hi = np.percentile(x, [low, high])
    if hi <= lo + 1e-6:
        return np.zeros_like(gray_u8, dtype=np.uint8)
    return np.clip((x - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)

def make_pseudo_rgb(gray_u8):
    raw_view = percentile_stretch_u8(gray_u8)
    clahe_view = _CLAHE.apply(raw_view)
    base = raw_view.astype(np.float32) / 255.0
    background = cv2.GaussianBlur(
        base, ksize=(0, 0), sigmaX=HIGHPASS_SIGMA, sigmaY=HIGHPASS_SIGMA
    )
    residual = base - background
    scale = float(np.percentile(np.abs(residual), 99.0))
    if scale > 1e-6:
        highpass = np.clip(0.5 + residual / (2.0 * scale), 0.0, 1.0)
    else:
        highpass = np.full_like(base, 0.5)
    highpass = np.round(highpass * 255.0).astype(np.uint8)
    views = np.stack([raw_view, clahe_view, highpass], axis=-1).astype(np.float32) / 255.0
    mean = views.mean(axis=(0, 1), keepdims=True)
    std = views.std(axis=(0, 1), keepdims=True)
    views = (views - mean) / np.maximum(std, ZSCORE_EPS)
    return np.transpose(views, (2, 0, 1)).astype(np.float32)

class ValidationDataset(Dataset):
    def __init__(self, frame, file_map):
        self.frame = frame.reset_index(drop=True)
        self.file_map = file_map

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        gray = load_gray_u8(self.file_map[row.image_id])
        mask = np.stack([rle_decode(row[d]) for d in DEFECTS]).astype(np.float32)
        return (
            torch.from_numpy(gray_norm(gray))[None],
            torch.from_numpy(make_pseudo_rgb(gray)),
            torch.from_numpy(mask),
            str(row.image_id),
        )


# Exp11 training dataset; explicit aug_bc argument replaces notebook global.
class SurfaceDataset(Dataset):
    def __init__(self, df, files, train=False, aug_bc=False):
        self.df, self.files, self.train = df, files, train
        self.aug_bc = aug_bc

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = np.asarray(Image.open(self.files[row.image_id]).convert("L"), dtype=np.float32) / 255.0
        mask = np.stack([rle_decode(row[d], (H, W)) for d in DEFECTS]).astype(np.float32)  # (4, H, W)

        if self.train:                        
            if np.random.rand() < 0.5:
                img, mask = img[:, ::-1], mask[:, :, ::-1]
            if np.random.rand() < 0.5:
                img, mask = img[::-1], mask[:, ::-1]

        if self.train and self.aug_bc:                      # brightness/contrast jitter (image only, mask unchanged)
            img = np.clip(img * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.1, 0.1), 0, 1)
        img = (img - 0.5) / 0.5
        return (torch.from_numpy(np.ascontiguousarray(img))[None],
                torch.from_numpy(np.ascontiguousarray(mask)))
