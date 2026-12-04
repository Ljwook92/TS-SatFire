"""CPU integration check on disjoint real fires. No benchmark results are produced."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
import pandas as pd
import inputs as d
from network import FireViT, SpreadUNet, FUSION_MODES
from run import evaluate, fit, report, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["raw", "clean", "assets"]:
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(4211)
    w = d.setup(a.raw, a.clean, a.assets)
    with TemporaryDirectory() as td:
        root = Path(td)
        examples = {}
        for role in ["train", "val", "test_ba"]:
            r = w[(w.ts == 6) & (w.role == role) & (w.nan_zero_positives > 0)].iloc[0]
            d.build_event(r.event, root, r.target_index + 1)
            examples[role] = w[
                (w.event == r.event) & (w.target_index == r.target_index)
            ]
        af = d.detection_rows("test_af", 6).iloc[0]
        d.build_event(af.event, root, af.target_index)
        frames = []
        for ts in (2, 4, 6):
            rows = {role: r[r.ts == ts] for role, r in examples.items()}
            stats = d.normalization(rows["train"], root)
            train, val, test = [
                d.Samples(rows[role], root, stats, ts)
                for role in ["train", "val", "test_ba"]
            ]
            sample = train[0]
            assert sample["v"].shape == (2, ts, 13, 256, 256) and sample["u"].shape == (
                ts,
                24,
                256,
                256,
            )
            assert sample["new"].sum() == rows["train"].iloc[0].nan_zero_positives
            assert np.isfinite(sample["v"]).all() and np.isfinite(sample["u"]).all()
            assert not np.any(sample["new"] & ~sample["eligible"])
            vit = FireViT(ts)
            fit(vit, train, val, "cpu", "vit", root / f"v{ts}", 1)
            temporal = {2: "mean_last", 4: "mean", 6: "mean_last_previous"}[ts]
            for mode in FUSION_MODES:
                torch.manual_seed(4211)
                model = SpreadUNet(deepcopy(vit), temporal, mode)
                arm = root / f"s{ts}-{mode}"
                features = (
                    torch.arange(ts, dtype=torch.float32)
                    .reshape(1, 1, ts, 1, 1)
                    .expand(1, 128, ts, 2, 2)
                )
                assert torch.equal(model.aggregate_time(features), features.mean(2))
                with torch.no_grad():
                    args = [
                        torch.as_tensor(sample[k])[None] for k in ("v", "valid", "u")
                    ]
                    pred = model(*args)[1]
                    if mode == "sum":
                        initial = deepcopy(model.state_dict())
                        baseline = pred.clone()
                        params = sum(p.numel() for p in model.parameters())
                    else:
                        assert all(
                            torch.equal(model.state_dict()[k], v)
                            for k, v in initial.items()
                        )
                        assert (
                            sum(p.numel() for p in model.parameters()) == params + 257
                        )
                        assert torch.equal(pred, baseline)
                        deep = torch.randn(1, 128, 2, 2)
                        vit_map = torch.randn_like(deep)
                        probe = deepcopy(model)
                        probe.fusion_gate.weight[0, 0] = 1
                        w = 2 * deep[:, :1].sigmoid()
                        torch.testing.assert_close(
                            probe.fuse(deep, vit_map), (2 - w) * deep + w * vit_map
                        )
                        del probe
                choice = fit(model, train, val, "cpu", "spread", arm, 1)
                assert choice["mode"] == mode
                if mode == "spatial_gate":
                    grad = model.fusion_gate.weight.grad
                    assert grad.isfinite().all() and grad.norm() > 0
                    assert model.fusion_gate.weight.norm() > 0
                if temporal != "mean":
                    grad = model.temporal_projection.weight.grad
                    assert grad.isfinite().all() and grad[:, 128:].norm() > 0
                for layer in [
                    model.projection,
                    model.vit.refine.project,
                    model.encoder.history[-1],
                    model.vit.heads[0][-1],
                    model.vit.heads[1][-1],
                    model.output,
                ]:
                    grad = layer.weight.grad
                    assert (
                        grad is not None and grad.isfinite().all() and grad.norm() > 0
                    )
                restored = SpreadUNet(FireViT(ts), temporal, mode)
                restored.load_state_dict(load(arm / "best.pt")["model"])
                f = evaluate(restored, test, "cpu", "spread", choice["threshold"])
                frames.append(f.assign(ts=ts, mode=mode))
                for role, task in [("test_af", "AF"), ("test_ba", "BA")]:
                    row = d.detection_rows(role, ts).iloc[:1]
                    ds = d.Samples(row, root, stats, ts, False)
                    frames.append(
                        evaluate(restored.vit, ds, "cpu", task).assign(ts=ts, mode=mode)
                    )
                assert choice == fit(restored, train, val, "cpu", "spread", arm, 1)
            print(f"TS{ts} checkpoints, gradients and aligned dates passed")
        common = pd.MultiIndex.from_frame(f[["event", "date"]])
        table = report(pd.concat(frames), common, root)
        assert len(table) == 36
        comparison = pd.read_csv(root / "comparison.csv")
        assert len(comparison) == 24
        assert (
            (comparison[comparison["mode"] == "sum"].filter(like="delta_") == 0)
            .all()
            .all()
        )
        assert not table.isna().any().any()
        print("Integration checks passed. Single-window metrics are not test scores.")


if __name__ == "__main__":
    main()
