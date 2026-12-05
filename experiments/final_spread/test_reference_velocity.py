from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import reference_velocity as m


class TestMotion(unittest.TestCase):
    def test_input_only_and_gaps(self):
        for t in (2, 4, 6):
            dates = [
                date(2021, 1, 1) + timedelta(days=k + (k >= 3)) for k in range(t + 1)
            ]
            df = pd.DataFrame(
                [dict(ts=t, indices=tuple(range(t)), event="e", target_index=t)]
            )
            ds = m.MotionSamples(df, Path("."), None, True)
            with patch.object(m.d, "dates", {"e": dates}, create=True), patch.object(
                m.data.Samples,
                "__getitem__",
                return_value={"u": np.zeros((t, 24, 256, 256), "f4")},
            ), patch.object(
                m.old, "motion", return_value=(np.array([1]), np.array([[5, 3, -4]]))
            ) as f:
                u = ds[0]["u"]
            self.assertEqual(
                [q.args[-1] for q in f.call_args_list],
                [k for k in range(1, t) if k != 3],
            )
            self.assertEqual(u.shape, (t, 27, 256, 256))
            self.assertFalse(u[0, 24:].any())
            np.testing.assert_equal(u[1, 24:, 0, 1], [5, 3, -4])
            if t > 3:
                self.assertFalse(u[3, 24:].any())

    def test_original_velocity_and_shared_start(self):
        torch.set_num_threads(2)
        for ts in (2, 4, 6):
            weights = m.r.FireViT(ts).state_dict()
            base, v = [m.model(ts, arm, weights) for arm in m.ARMS]
            self.assertEqual(v.encoder.history[0][0].in_channels, 6)
            self.assertEqual(v.encoder.full[0].in_channels, 27)
            if ts == 4:
                original = m.old.model_for("velocity", weights)
                torch.testing.assert_close(original.state_dict(), v.state_dict())
            with torch.no_grad():
                x = torch.randn(1, ts, 27, 16, 16)
                for a, b in zip(base.encoder(x[:, :, :24]), v.encoder(x)):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_reference_reuse(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            source = root / "reference-check"
            source.mkdir()
            out = root / "new"
            out.mkdir()
            args = SimpleNamespace(ts=4, out=out, source=None, fresh=False)
            identity = dict(seed=4211, cache="a", stats="b", code={})
            m.data.freeze(
                source / "settings.json", dict(ts=[4], arms=["full"], **identity)
            )
            with self.assertRaises(ValueError):
                m.select_source(args, identity)
            meta = {"epoch": 1, "macro_iou": 0.625}
            for name, n in [("vit", 30), ("full", 20)]:
                dest = source / "ts4" / name
                dest.mkdir(parents=True)
                torch.save(dict(model={}, **meta), dest / "best.pt")
                pd.DataFrame(dict(epoch=range(1, n + 1), macro_iou=[0.625] * n)).to_csv(
                    dest / "history.csv", index=False
                )
            m.data.freeze(dest / "selection.json", dict(vit=meta, spread=meta))
            self.assertEqual(m.select_source(args, identity), source.resolve())
            self.assertEqual(m.select_source(args, identity), source.resolve())
            with self.assertRaises(ValueError):
                m.select_source(args, dict(identity, seed=0))

    def test_matched_scoring(self):
        a = pd.DataFrame(
            dict(
                event=["a", "a", "b"],
                target_date=["1", "2", "1"],
                mode="fixed",
                tp=[1, 0, 1],
                fn=[0, 0, 0],
                fp=0,
                iou=[1.0, 1.0, 1.0],
                f1=[1.0, 1.0, 1.0],
                any_finite=[True, False, True],
                calendar_consecutive=[True, True, False],
                lead_days=[1, 1, 2],
            )
        )
        b = a.copy()
        b.loc[2, ["tp", "fn", "iou", "f1"]] = [0, 1, 0.0, 0.0]
        with TemporaryDirectory() as td:
            f = m.compare(dict(full=a, velocity=b), Path(td), "test")
            row = f.query("arm=='velocity' and cohort=='source_order'").iloc[0]
            self.assertEqual(row.delta_iou_pp, -50)
            self.assertEqual(row.delta_fn, 1)
            with self.assertRaises(AssertionError):
                m.compare(dict(full=a, velocity=b.iloc[:-1]), Path(td), "test")
