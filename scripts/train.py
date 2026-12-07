"""Exp11 EfficientNet-B3 training, extracted from notebook (28), cells 18–21.
This is not the original scratch or ResNet34 training recipe.
Default is a small smoke test; use --full --wandb for a full logged training run.
"""
import argparse
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .config import COMMON_PATH, SEED
from .dataset import SurfaceDataset, load_training_split
from .models import build_effb3_unet
from .metrics import official_metric_from_arrays

class PairDiceBCELoss(nn.Module):
    def __init__(self, smooth=1.0, dice_weight=1.0):
        super().__init__(); self.smooth = smooth; self.dice_weight = dice_weight
    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        p = torch.sigmoid(logits)
        inter = (p * targets).sum((2, 3))
        denom = p.sum((2, 3)) + targets.sum((2, 3))
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        positive_pairs = targets.sum((2, 3)) > 0
        dice_loss = (1 - dice)[positive_pairs].mean() if positive_pairs.any() else logits.sum() * 0.0
        return bce + self.dice_weight * dice_loss

@torch.no_grad()
def evaluate_official(model, loader, threshold=0.5, *, device, criterion):
    model.eval(); all_probs=[]; all_targets=[]; loss_total=0.0; seen=0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        logits = model(xb)
        loss_total += criterion(logits.float(), yb).item()*xb.size(0); seen += xb.size(0)
        all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        all_targets.append(yb.cpu().numpy().astype(np.uint8))
    probs=np.concatenate(all_probs); targets=np.concatenate(all_targets)
    metrics=official_metric_from_arrays(probs, targets, thresholds=threshold)
    metrics["val_loss"] = loss_total/max(seen,1)
    return metrics, probs, targets

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=COMMON_PATH)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-entity", default=os.getenv("WANDB_ENTITY"))
    parser.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT", "24f3001385-t32026"))
    args = parser.parse_args()
    QUICK = not args.full
    EXP = "exp11_effb3_unet_balanced" + ("_quickcheck" if QUICK else "")
    BATCH_SIZE = 4 if QUICK else 12
    VAL_BATCH_SIZE = 4 if QUICK else 16
    EPOCHS = 1 if QUICK else 30
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 0 if QUICK else 2
    GRAD_ACCUM_STEPS = 1 if QUICK else 2
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    tr_df, va_df = load_training_split(args.data)
    # Unlike the original notebook's unused *_run variables, apply the small split in smoke mode.
    if QUICK:
        tr_df = tr_df.sample(n=min(48, len(tr_df)), random_state=SEED).reset_index(drop=True)
        va_df = va_df.sample(n=min(24, len(va_df)), random_state=SEED).reset_index(drop=True)
    train_files = {p.stem: p for p in (args.data / "train").iterdir() if p.is_file()}
    train_ds = SurfaceDataset(tr_df, train_files, train=True, aug_bc=False)
    val_ds = SurfaceDataset(va_df, train_files, train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    val_loader = DataLoader(val_ds, batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    criterion = PairDiceBCELoss().to(device)
    model = build_effb3_unet().to(device)
    run = None
    if args.wandb:
        import wandb
        key = os.getenv("WANDB_API_KEY")
        if not key:
            try:
                from kaggle_secrets import UserSecretsClient
                key = UserSecretsClient().get_secret("WANDB_API_KEY")
            except Exception:
                key = None
        if key:
            wandb.login(key=key)
        else:
            wandb.login()
        run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, name=EXP,
                         config=dict(architecture="Unet-EfficientNet-B3", encoder_pretrained="imagenet",
                                     loss="BCE + positive-pair Dice", seed=SEED, epochs=EPOCHS,
                                     batch_size=BATCH_SIZE, effective_batch_size=BATCH_SIZE*GRAD_ACCUM_STEPS,
                                     lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, optimizer="AdamW",
                                     scheduler="CosineAnnealingLR", quick_mode=QUICK))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    BEST_CKPT = str(output / ("exp11_effb3_unet_quickcheck.pt" if QUICK else "exp11_effb3_unet_best.pt"))
    best_official = -1.0
    history=[]

    for epoch in range(1, EPOCHS+1):
        start=time.time(); model.train(); optimizer.zero_grad(set_to_none=True)
        running=0.0; seen=0
        for step,(xb,yb) in enumerate(train_loader, start=1):
            xb,yb=xb.to(device,non_blocking=True),yb.to(device,non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits=model(xb)
                loss=criterion(logits.float(),yb)/GRAD_ACCUM_STEPS
            scaler.scale(loss).backward()
            if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            running += loss.item()*GRAD_ACCUM_STEPS*xb.size(0); seen += xb.size(0)
        scheduler.step()
        val_metrics, _, _ = evaluate_official(model,val_loader,threshold=0.5,device=device,criterion=criterion)
        row={"epoch":epoch,"train_loss":running/max(seen,1),**val_metrics,
             "lr":optimizer.param_groups[0]["lr"],"epoch_seconds":time.time()-start}
        history.append(row)
        if run is not None: run.log(row,step=epoch)
        print(f"epoch {epoch:02d}/{EPOCHS} | train={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | "
              f"official={row['official_score']:.5f} | FG-Dice={row['foreground_dice']:.4f} | "
              f"pixel+={row['pixel_positive_score']:.5f} | empty={row['empty_accuracy']:.4f}")
        if val_metrics["official_score"] > best_official:
            best_official=val_metrics["official_score"]
            torch.save({"model_state_dict":model.state_dict(),"epoch":epoch,
                        "official_score":best_official,"config":dict(encoder="efficientnet-b3",in_channels=1,classes=4)},BEST_CKPT)
            print("  saved new best:",BEST_CKPT)

    history_df = pd.DataFrame(history)
    history_df.to_csv(output / (EXP + "_history.csv"), index=False)
    print(history_df.tail())
    if run is not None:
        run.log({"training_history": wandb.Table(dataframe=history_df),
                 "best_official_score_at_0.5": best_official})
        run.finish()
    print("Best checkpoint:", BEST_CKPT, "| local score:", best_official)

if __name__ == "__main__":
    main()
