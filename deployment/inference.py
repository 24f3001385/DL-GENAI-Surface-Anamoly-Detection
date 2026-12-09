"""CPU inference for the exported EfficientNet-B3 U-Net."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch

H, W = 128, 800
CLASSES = ('A', 'B', 'C', 'D')
COLORS = np.array([[240,72,72],[255,194,48],[45,155,255],[55,208,135]],dtype=np.float32)
THRESHOLDS = np.array([.4,.6,.3,.3])
AREAS = np.array([100,200,100,200])
GATES = np.array([.9,0,.6,.6])


def load_model(path):
    # Only load the artifact exported from your own trained model.
    torch.set_num_threads(2)
    return torch.jit.load(str(path), map_location='cpu').eval()


def preprocess(image):
    gray = np.asarray(image.convert('L').resize((W,H)), dtype=np.uint8)
    x = (gray.astype(np.float32)/255.0 - .5)/.5
    return gray, torch.from_numpy(x)[None,None]


@torch.inference_mode()
def predict(model, image, tta=False, postprocess=True):
    gray, x = preprocess(image)
    probs = model(x).sigmoid()
    if tta:
        for dims in ((2,), (3,), (2,3)):
            probs = probs + model(x.flip(dims)).sigmoid().flip(dims)
        probs = probs / 4
    p = probs[0].float().numpy()
    if p.shape != (4,H,W):
        raise ValueError(f'Expected (4,128,800), received {p.shape}')
    thresholds = THRESHOLDS if postprocess else np.full(4,.5)
    masks = p >= thresholds[:,None,None]
    if postprocess:
        keep = (masks.sum((1,2)) > AREAS) & (p.max((1,2)) > GATES)
        masks &= keep[:,None,None]
    return gray, p, masks


def overlay(gray, masks):
    base = np.repeat(gray[...,None],3,axis=2).astype(np.float32)
    count = masks.sum(axis=0)
    color = np.einsum('chw,ck->hwk',masks.astype(np.float32),COLORS)
    active = count > 0
    base[active] = .45*base[active] + .55*color[active]/count[active,None]
    return base.clip(0,255).astype(np.uint8)


def rle_encode(mask):
    pixels = mask.astype(np.uint8).flatten(order='F')
    padded = np.concatenate(([0],pixels,[0]))
    runs = np.where(padded[1:] != padded[:-1])[0]+1
    runs[1::2] -= runs[::2]
    return ' '.join(map(str,runs)) or ' '
