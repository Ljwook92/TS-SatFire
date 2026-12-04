"""Check V3 signs, channel placement, shared initialization and the whole CPU smoke run."""

import numpy as np
import torch
from pathlib import Path
import inputs as d
from network import FireViT, SpreadUNet


def check():
    angles = np.array([0, 90, 180, 270, 360, 359, 1, -1, 361, np.nan], dtype="f4")
    z = d.direction_components(angles)
    np.testing.assert_allclose(
        z[:, :5], [[0, 1, 0, -1, 0], [1, 0, -1, 0, 1]], atol=1e-6
    )
    np.testing.assert_allclose(
        d.wind_components(np.ones(10), angles), -z, equal_nan=True
    )
    assert np.isnan(z[:, 7:]).all() and np.linalg.norm(z[:, 5] - z[:, 6]) < 0.04
    assert (d.wind_components(np.zeros(10), angles) == 0).all()
    assert np.isnan(d.wind_components(-np.ones(10), angles)).all()
    np.testing.assert_allclose(
        d.forecast_components(np.ones(2), np.array([-30.0, -90.0])),
        d.wind_components(np.ones(2), np.array([330.0, 270.0])),
    )
    assert np.isnan(d.forecast_components(np.ones(1), np.array([-9999.0]))).all()
    torch.manual_seed(4211)
    vit = FireViT(4)

    def init(mode):
        torch.manual_seed(4211)
        return SpreadUNet(vit, mode)

    a, b = init("scalar"), init("vectors")
    for name, x in a.state_dict().items():
        y = b.state_dict()[name]
        if name == "encoder.full.0.weight":
            y = torch.cat((y[:, :11], y[:, 12:]), 1)
        assert torch.equal(x, y), name
    print("Parameters", *[sum(q.numel() for q in m.parameters()) for m in [a, b]])
    assert len(d.VECTOR_INPUTS) == 25 and d.VECTOR_INPUTS[-3:] == d.B_NAMES


if __name__ == "__main__":
    check()
    import subprocess, sys
    from tempfile import TemporaryDirectory
    import shutil

    with TemporaryDirectory() as tmp:
        code = Path(tmp) / "code"
        code.mkdir()
        for n in ("inputs.py", "run.py", "network.py"):
            shutil.copyfile(Path(__file__).with_name(n), code / n)
        cmd = [
            sys.executable,
            "-u",
            str(code / "run.py"),
            "--out",
            tmp,
            *sys.argv[1:],
            "--cpu-check",
        ]
        subprocess.run(cmd, check=True)
        before = [x.stat().st_mtime_ns for x in sorted(Path(tmp).rglob("last.pt"))]
        assert len(before) == 3
        subprocess.run(cmd, check=True)
        assert before == [
            x.stat().st_mtime_ns for x in sorted(Path(tmp).rglob("last.pt"))
        ]
        print("CPU checks passed. Tiny sample metrics are diagnostics only.")
