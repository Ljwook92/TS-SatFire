"""CPU check with a missing value and a nonzero mean."""

from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from train import compute_stats, EnvZero

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "train").mkdir()
    old = np.stack([np.ones(50), np.ones(50)]).astype("f4")
    np.save(root / "stats.npy", old)
    a = np.full((41, 256, 256), 4, dtype="f4")
    a[17:36, :128, :] = np.nan
    np.save(root / "train/000.npy", a)
    stats, audit = compute_stats(root, {"train": [0]}, ["train"])
    assert (audit.nan == 512).all()
    assert np.all(stats[:, 26:45] == 2)
    assert np.array_equal(stats[:, :26], old[:, :26])
    assert np.array_equal(stats[:, 45:], old[:, 45:])
    sample = EnvZero.__new__(EnvZero)
    sample.ustats = stats[:, 26:45, None, None]
    x = a[17:36].copy()
    y = sample.normalize(x, sample.ustats)
    assert (y[:, :128] == -1).all() and (y[:, 128:] == 1).all()
    assert (sample.normalize(a[17:36], sample.ustats.copy())[:, :128] == 0).all()
    print("PASS zero before standardization for environmental channels only")
