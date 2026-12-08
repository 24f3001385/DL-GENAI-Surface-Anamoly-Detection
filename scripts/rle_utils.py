"""Column-major, one-indexed RLE. Source: notebook (40), cells 3, 14."""
import numpy as np
import pandas as pd
from .config import H, W

def rle_decode(rle, shape=(H, W)):
    if pd.isna(rle) or str(rle).strip() == "":
        return np.zeros(shape, dtype=np.uint8)
    values = np.asarray(list(map(int, str(rle).split())), dtype=np.int64)
    starts = values[0::2] - 1
    lengths = values[1::2]
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(starts, lengths):
        flat[start:start + length] = 1
    return flat.reshape(shape, order="F")

def rle_encode(mask):
    pixels = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    padded = np.concatenate([[0], pixels, [0]])
    changes = np.where(padded[1:] != padded[:-1])[0] + 1
    changes[1::2] -= changes[::2]
    return " ".join(map(str, changes))

def valid_rle(value):
    value = str(value)
    if value.strip() == "":
        return True
    try:
        values = np.asarray(list(map(int, value.split())), dtype=np.int64)
    except Exception:
        return False
    if len(values) % 2:
        return False
    starts, lengths = values[0::2], values[1::2]
    ends = starts + lengths - 1
    return bool(
        (starts >= 1).all()
        and (lengths >= 1).all()
        and (starts[1:] > ends[:-1]).all()
        and (ends <= H * W).all()
    )
