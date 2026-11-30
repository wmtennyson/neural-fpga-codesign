"""Load the MIT-BIH heartbeat dataset (Kaggle version, Kachuee et al., ICHI 2018).

Each CSV row is one heartbeat: 187 signal values (already normalized to [0, 1]
and zero-padded) followed by the class label in the last column.

Classes (AAMI EC57):
    0 = N (normal), 1 = S (supraventricular ectopic), 2 = V (ventricular ectopic),
    3 = F (fusion), 4 = Q (unknown / paced)
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
N_SAMPLES = 187


def load_split(data_dir, split):
    """Return (X, y) for split 'train' or 'test'.

    X has shape (num_beats, 1, 187), float32, i.e. PyTorch's (batch, channels, length).
    y has shape (num_beats,), int64.
    """
    path = Path(data_dir) / f"mitbih_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Kaggle 'ECG Heartbeat Categorization "
            f"Dataset' and put mitbih_train.csv / mitbih_test.csv in {data_dir}/"
        )
    arr = pd.read_csv(path, header=None).to_numpy(dtype=np.float32, copy=True)
    if arr.shape[1] != N_SAMPLES + 1:
        raise ValueError(f"Expected {N_SAMPLES + 1} columns in {path}, got {arr.shape[1]}")
    X = arr[:, :N_SAMPLES][:, None, :]
    y = arr[:, N_SAMPLES].astype(np.int64)
    return X, y
