"""Final notebook constants; source: notebook (40), cells 1, 6, 9."""
from pathlib import Path
import torch
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H, W = 128, 800
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
COMMON_PATH = Path("/kaggle/input/competitions/industrial-surface-defect-detection/public")
BATCH_SIZE = 16
NUM_WORKERS = 2
USE_TTA = DEVICE.type == "cuda"
TTA_VIEWS = 4
ENSEMBLE_THR = [0.4, 0.3, 0.4, 0.3]
ENSEMBLE_AREA = [100, 200, 200, 400]
ENSEMBLE_GATE = [0.0, 0.0, 0.8, 0.6]
