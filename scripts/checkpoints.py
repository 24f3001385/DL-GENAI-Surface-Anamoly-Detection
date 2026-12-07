"""Load only explicitly selected, trusted project checkpoints.
Archive reconstruction and state extraction follow notebook (40), cell 5.
"""
from pathlib import Path
import tempfile
import zipfile
import torch
from .models import build
from .config import DEVICE

def rezip_folder(folder, out_path):
    folder = Path(folder)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, arcname=f"{folder.name}/{f.relative_to(folder).as_posix()}")

def first_conv_inch(state):
    """Input channels = dim 1 of the first 4-D convolution weight."""
    for value in state.values():
        if torch.is_tensor(value) and value.ndim == 4:
            return int(value.shape[1])
    return None

def torch_load_state(path):
    # weights_only=False is needed for older torch.save archive layouts.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")

def load_member(path, encoder, in_channels, device=DEVICE):
    path = Path(path)
    if path.is_dir():
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "checkpoint.pt"
            rezip_folder(path, archive)
            state = torch_load_state(archive)
    else:
        state = torch_load_state(path)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint: {path}")
    state = {(name[7:] if name.startswith("module.") else name): value
             for name, value in state.items() if torch.is_tensor(value)}
    if first_conv_inch(state) != in_channels:
        raise ValueError(f"Incorrect input channels for {path}")
    model = build("unet", encoder, in_channels)
    model.load_state_dict(state, strict=True)
    print(f"Loaded {encoder} ({in_channels}ch): {path}")
    return model.to(device).eval()
