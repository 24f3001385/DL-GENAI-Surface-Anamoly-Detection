"""Ensemble V4 inference extracted from notebook (40), cells 6, 9, 12–14.
Run from repository root: python -m scripts.inference
No scratch checkpoint or previously generated prediction CSV/JSON is needed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .config import (DEVICE, DEFECTS, H, W, SEED, COMMON_PATH, BATCH_SIZE,
                     USE_TTA, TTA_VIEWS, ENSEMBLE_THR, ENSEMBLE_AREA, ENSEMBLE_GATE)
from .dataset import load_gray_u8, gray_norm, make_pseudo_rgb
from .rle_utils import rle_encode, rle_decode, valid_rle
from .checkpoints import load_member

@torch.no_grad()
def predict_probabilities(model, x, use_tta=USE_TTA):
    model.eval()
    p = torch.sigmoid(model(x))
    if use_tta:
        p = p + torch.sigmoid(model(x.flip(3))).flip(3)
        p = p + torch.sigmoid(model(x.flip(2))).flip(2)
        if TTA_VIEWS == 4:
            p = p + torch.sigmoid(model(x.flip(2).flip(3))).flip(3).flip(2)
        p = p / TTA_VIEWS
    return p

@torch.no_grad()
def predict_test_probabilities(sample_submission, test_files, resnet34_model,
                               effb3_model, resnext50_rgb_model, batch_size=16):
    sample_ids = sample_submission["image_id"].drop_duplicates().tolist()
    all_probs = []
    for start in range(0, len(sample_ids), batch_size):
        batch_ids = sample_ids[start:start + batch_size]
        grays = [load_gray_u8(test_files[image_id]) for image_id in batch_ids]
        xg = torch.from_numpy(np.stack([gray_norm(g) for g in grays]))[:, None].to(DEVICE)
        xr = torch.from_numpy(np.stack([make_pseudo_rgb(g) for g in grays])).to(DEVICE)
        p1 = predict_probabilities(resnet34_model, xg)
        p2 = predict_probabilities(effb3_model, xg)
        p3 = predict_probabilities(resnext50_rgb_model, xr)
        probs = (p1 + p2 + p3) / 3.0
        all_probs.append(probs.half().cpu().numpy())
    return sample_ids, np.concatenate(all_probs)

def create_submission(ids, probs, thresholds, min_areas, gates, output_path, sample_submission):
    pred_lookup = {}
    for i, image_id in enumerate(ids):
        for k, defect in enumerate(DEFECTS):
            binary = (probs[i, k] > thresholds[k]).astype(np.uint8)
            keep = (int(binary.sum()) > int(min_areas[k])) and (float(probs[i, k].max()) > float(gates[k]))
            pred_lookup[(image_id, defect)] = rle_encode(binary) if keep else " "

    submission = sample_submission.copy()
    submission["mask_rle"] = [
        pred_lookup[(image_id, defect)]
        for image_id, defect in zip(submission["image_id"], submission["defect_type"])
    ]
    submission.to_csv(output_path, index=False)
    return submission

def validate_submission(output_path, sample_submission):
    check = pd.read_csv(output_path, keep_default_na=False)
    assert list(check.columns) == list(sample_submission.columns)
    assert len(check) == len(sample_submission)
    for col in ("ID", "image_id", "defect_type"):
        if col in check.columns:
            assert (check[col].astype(str).values == sample_submission[col].astype(str).values).all()
    assert not (check["mask_rle"].astype(str) == "").any(), "Empty strings found; use a single space for empty masks."

    bad_rows = [i for i, value in enumerate(check["mask_rle"]) if not valid_rle(value)]
    assert not bad_rows, f"Invalid RLE rows: {bad_rows[:10]}"

    nonempty_rows = np.flatnonzero(check["mask_rle"].astype(str).str.strip().ne("").values)
    rng = np.random.default_rng(SEED)
    for idx in rng.choice(nonempty_rows, size=min(200, len(nonempty_rows)), replace=False):
        encoded = str(check.loc[idx, "mask_rle"]).strip()
        decoded = rle_decode(encoded, (H, W))
        assert rle_encode(decoded) == encoded, f"RLE round-trip failed at row {idx}"

    print("PASS — submission format, ordering, empty-mask convention, and RLE checks.")
    print("Final file:", output_path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=COMMON_PATH)
    parser.add_argument("--r34", default="/kaggle/input/datasets/ankush0o7/best-unet-resnet34-pair-aug-r34a/best_unet_resnet34_pair-aug-r34")
    parser.add_argument("--effb3", default="/kaggle/input/datasets/ankush0o7/exp11-effb3-unet-bestfinal/exp11_effb3_unet_best")
    parser.add_argument("--resnext50", default="/kaggle/input/datasets/ankush0o7/exp15-resnext50-sampler-best/exp15_resnext50_sampler_best")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/submission.csv"))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    assert USE_TTA and TTA_VIEWS == 4, "Enable GPU for original four-view TTA."
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    sample_submission = pd.read_csv(args.data / "sample_submission.csv")
    assert len(sample_submission) == 12000, "Unexpected sample submission size"
    test_files = {p.stem: p for p in (args.data / "test").iterdir() if p.is_file()}
    r34 = load_member(args.r34, "resnet34", 1)
    eff = load_member(args.effb3, "efficientnet-b3", 1)
    rx = load_member(args.resnext50, "resnext50_32x4d", 3)
    ids, probs = predict_test_probabilities(sample_submission, test_files, r34, eff, rx, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission = create_submission(ids, probs, ENSEMBLE_THR, ENSEMBLE_AREA, ENSEMBLE_GATE,
                                   args.output, sample_submission)
    validate_submission(args.output, sample_submission)
    print("Saved", args.output, submission.shape)

if __name__ == "__main__":
    main()
