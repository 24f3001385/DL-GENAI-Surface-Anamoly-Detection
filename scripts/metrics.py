"""Macro positive-pair metrics (final notebook) and competition-score implementation (Exp11).
The competition-score function is the historical local implementation, not a verified remote evaluator.
"""
import numpy as np
import pandas as pd
import torch
from .config import DEFECTS

def metric_report(probs, targets, thresholds=0.5, min_areas=0, gates=0.0):
    probs = np.asarray(probs, dtype=np.float32)
    targets = np.asarray(targets).astype(bool)
    n, c, h, w = targets.shape
    th = np.broadcast_to(np.asarray(thresholds, dtype=np.float32), (c,)).reshape(1,c,1,1)
    area_cut = np.broadcast_to(np.asarray(min_areas, dtype=np.int64), (c,)).reshape(1,c)
    gate_cut = np.broadcast_to(np.asarray(gates, dtype=np.float32), (c,)).reshape(1,c)

    pred = probs >= th
    pred_area = pred.sum(axis=(2,3))
    max_prob = probs.max(axis=(2,3))
    keep = (pred_area > area_cut) & (max_prob > gate_cut)
    pred &= keep[:,:,None,None]

    true_area = targets.sum(axis=(2,3))
    pred_area = pred.sum(axis=(2,3))
    intersection = (pred & targets).sum(axis=(2,3))
    positive = true_area > 0
    empty = ~positive

    dice_each = (2.0 * intersection) / np.maximum(pred_area + true_area, 1)
    iou_each = intersection / np.maximum(pred_area + true_area - intersection, 1)
    precision_each = intersection / np.maximum(pred_area, 1)
    recall_each = intersection / np.maximum(true_area, 1)

    rows = []
    for k, defect in enumerate(DEFECTS):
        pos = positive[:, k]
        emp = empty[:, k]
        rows.append({
            "defect": defect,
            "Dice": float(dice_each[pos, k].mean()) if pos.any() else np.nan,
            "IoU": float(iou_each[pos, k].mean()) if pos.any() else np.nan,
            "Precision": float(precision_each[pos, k].mean()) if pos.any() else np.nan,
            "Recall": float(recall_each[pos, k].mean()) if pos.any() else np.nan,
            "Empty accuracy": float((pred_area[emp, k] == 0).mean()) if emp.any() else np.nan,
            "Positive pairs": int(pos.sum()),
            "Empty pairs": int(emp.sum()),
        })
    frame = pd.DataFrame(rows)
    macro = {
        "Dice": float(frame["Dice"].mean()),
        "IoU": float(frame["IoU"].mean()),
        "Precision": float(frame["Precision"].mean()),
        "Recall": float(frame["Recall"].mean()),
        "Empty accuracy": float(frame["Empty accuracy"].mean()),
    }
    return frame, macro

@torch.no_grad()
def official_metric_from_arrays(probs, targets, thresholds=0.5, min_areas=0, gates=0.0):
    probs = np.asarray(probs, dtype=np.float32)
    targets = np.asarray(targets) > 0
    n, c, h, w = targets.shape
    th = np.broadcast_to(np.asarray(thresholds, dtype=np.float32), (c,)).reshape(1,c,1,1)
    area_cut = np.broadcast_to(np.asarray(min_areas, dtype=np.int64), (c,)).reshape(1,c)
    gate_cut = np.broadcast_to(np.asarray(gates, dtype=np.float32), (c,)).reshape(1,c)
    pred = probs >= th
    pred_area = pred.sum(axis=(2,3))
    max_prob = probs.max(axis=(2,3))
    keep = (pred_area > area_cut) & (max_prob > gate_cut)
    pred &= keep[:,:,None,None]
    pred_area = pred.sum(axis=(2,3))
    true_area = targets.sum(axis=(2,3))
    intersection = (pred & targets).sum(axis=(2,3))
    positive = true_area > 0
    empty = ~positive
    dice = (2.0 * intersection) / np.maximum(pred_area + true_area, 1)
    foreground_dice = float(dice[positive].mean()) if positive.any() else 0.0
    empty_accuracy = float((pred_area[empty] == 0).mean()) if empty.any() else 0.0
    mean_fp_fraction = float((pred_area[empty].astype(np.float64) / (h*w)).mean()) if empty.any() else 0.0
    pixel_positive_score = 1.0 - mean_fp_fraction
    score = 0.70*foreground_dice + 0.20*pixel_positive_score + 0.10*empty_accuracy
    return {"official_score": score, "foreground_dice": foreground_dice,
            "pixel_positive_score": pixel_positive_score, "empty_accuracy": empty_accuracy,
            "mean_fp_pixel_fraction": mean_fp_fraction,
            "positive_pairs": int(positive.sum()), "empty_pairs": int(empty.sum())}
