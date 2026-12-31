"""CPU test with synthetic georeferenced inputs and a repeated fire pixel."""

from pathlib import Path
from tempfile import TemporaryDirectory
import rasterio
import igarss as m
import numpy as np
import torch
import pandas as pd
import json
import os


def test_fixture():
    os.environ.pop("TS_SATFIRE_ROOT", None)
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        m.CACHE = root / "cache"
        m.OUT = root / "out"
        m.OUT.mkdir()
        e = "fire"
        p = m.CACHE / e
        p.mkdir(parents=True)
        raw = root / e / "VIIRS_Day"
        raw.mkdir(parents=True)
        dates = [f"2021-02-0{k}" for k in range(1, 8)]
        (m.CACHE / "complete").touch()
        (m.CACHE / "metadata.json").write_text(
            json.dumps(dict(raw=tmp, dates={e: dates}))
        )
        past = np.zeros((256, 256), bool)
        for k, date in enumerate(dates):
            a = np.zeros((8, 384, 384), dtype="f4")
            a[7] = np.nan
            a[7, 129, 129] = 1
            if k in [1, 6]:
                a[6, 128, 128] = 1
            if k == 6:
                a[6, 130, 130] = 1
            y = a[6, 128:, 128:].astype(bool) & ~past
            past |= y
            with rasterio.open(
                raw / f"{date}.tif",
                "w",
                driver="GTiff",
                height=384,
                width=384,
                count=8,
                dtype="float32",
                transform=rasterio.transform.from_origin(-120, 40, 0.01, 0.01),
            ) as ds:
                ds.write(a)
            np.savez(
                p / f"{k:03}.npz", date=date, new=np.packbits(y), past=np.packbits(past)
            )
            np.save(p / f"{k:03}.npy", np.zeros((41, 256, 256), dtype="f4"))
        d = pd.DataFrame(
            [
                dict(
                    event=e,
                    role="train",
                    target_index=6,
                    first_input=dates[0],
                    last_input=dates[5],
                    target_date=dates[6],
                    label_sel=1,
                    nan_zero_positives=1,
                )
            ]
        )
        m.roster = lambda: d
        m.CSV = m.CACHE / "metadata.json"
        m.prepare()
        ds = m.Data("train")
        ds.aug = False
        x, y, ok = ds[0]
        assert x.shape == (27, 6, 256, 256) and x[26, :, 1, 1].sum() == 6
        assert y.sum() == 1 and y[0, 2, 2] and not ok[0, 0, 0]
        ds.aug = True
        for _ in range(4):
            x, y, ok = ds[0]
            assert (y * ok).sum() == 1 and ok.sum() == 65535
        net = m.build_model("learned", 6)
        assert m.count_params(net) == 24279568
        x = torch.randn(2, 27, 6, 32, 32)
        y = torch.zeros(2, 1, 32, 32)
        y[:, :, 3, 3] = 1
        ok = torch.ones_like(y, dtype=torch.bool)
        loss = m.step(net, (x, y, ok), m.ProgressionLoss(112.878), torch.device("cpu"))
        loss.backward()
        assert all(
            torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
        )
        print("PASS CPU")


if __name__ == "__main__":
    test_fixture()
