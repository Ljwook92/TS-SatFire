"""CPU invariants. Run with python -m unittest test_paired in this directory."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import paired as p
import variants as v


class PairedTests(TestCase):
    def test_schedule(self):
        rows = [
            dict(event=e)
            for e, n in enumerate((11, 2, 4, 1, 7, 6, 1, 1, 1))
            for _ in range(n)
        ]
        for epoch in range(1, 21):
            ordered, mixed = [v.plan(rows, epoch, a) for a in v.ARMS["mixed"]]
            self.assertEqual(list(map(len, ordered)), list(map(len, mixed)))
            self.assertEqual(sum(ordered, []), sum(v.plan(rows, epoch, "base"), []))
            self.assertEqual(sorted(sum(mixed, [])), list(range(len(rows))))
            for b in mixed:
                self.assertEqual(len({rows[i]["event"] for i in b}), len(b))
            for event in set(q["event"] for q in rows):
                indices = [i for i in sum(mixed, []) if rows[i]["event"] == event]
                self.assertEqual(indices, sorted(indices))

    def test_displacement(self):
        y, x = np.indices((13, 13))
        xy = np.stack((x * 0.4, -y * 0.3), axis=-1)
        a = np.zeros(x.shape, bool)
        a[4:9, 4:9] = True
        a[6, 6] = False
        b = a.copy()
        b[6, 6] = b[6, 9] = b[3, 6] = b[0, 0] = True
        idx, vals = v.displacement(a, b, xy)
        self.assertEqual(set(idx), {6 * 13 + 9, 3 * 13 + 6})
        vectors = dict(zip(idx, vals))
        np.testing.assert_allclose(vectors[6 * 13 + 9], [0.4, 0.4, 0])
        np.testing.assert_allclose(vectors[3 * 13 + 6], [0.3, 0, 0.3])
        self.assertEqual(len(v.displacement(a, a, xy)[0]), 0)
        self.assertEqual(len(v.displacement(np.zeros_like(a), a, xy)[0]), 0)

    def test_input_dates(self):
        frame = pd.DataFrame([dict(event="fire", target_index=11, ts=4)])
        data = v.Samples(frame, Path("."), None, "velocity")
        with patch.object(
            v.d.Samples,
            "__getitem__",
            return_value={"event": "fire", "u": np.zeros((4, 24, 256, 256), "f4")},
        ), patch.object(
            v, "motion", return_value=(np.array([1]), np.ones((1, 3)))
        ) as motion:
            z = data[0]["u"]
            self.assertEqual([c.args[-1] for c in motion.call_args_list], [8, 9, 10])
            self.assertFalse(z[0, -3:].any())
            self.assertEqual(z[:, -3:].sum(), 9)

    def test_neutral_start(self):
        torch.set_num_threads(2)
        weights = v.r.FireViT(4).state_dict()
        a, b = [v.model_for(arm, weights) for arm in v.ARMS["velocity"]]
        self.assertEqual(
            [sum(q.numel() for q in m.parameters()) for m in (a, b)], [643204, 647092]
        )
        with torch.no_grad():
            x = torch.randn(1, 4, 27, 16, 16)
            for left, right in zip(a.encoder(x[:, :, :24]), b.encoder(x)):
                torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-4)
            self.assertEqual(b.encoder.history[0][0].in_channels, 6)
            self.assertEqual(b.fusion, "spatial_gate")

    def test_macro_and_missing_dates(self):
        f = pd.DataFrame(
            dict(
                event=["x", "x", "y"],
                date=["a", "b", "c"],
                tp=[1, 0, 0],
                fp=[0, 0, 0],
                fn=[0, 0, 1],
                task="spread",
                iou=[1.0, 1.0, 0.0],
                f1=[1.0, 1.0, 0.0],
            )
        )
        truth = f.assign(target_date=f.date, nan_zero_positives=f.tp + f.fn)
        p.validate_spread(f, truth)
        with self.assertRaises(ValueError):
            p.validate_spread(f.iloc[:-1], truth)
        arms = v.ARMS["velocity"]
        with TemporaryDirectory() as td:
            flags = f[["event", "date"]].assign(any_finite=[True, False, True])
            result = p.report(dict.fromkeys(arms, f), arms, Path(td), "test", flags)
            self.assertEqual(result.windows.tolist(), [3, 2, 2] * 2)
            self.assertEqual(result.macro_iou.tolist(), [0.5] * 6)
            self.assertTrue(result.delta_macro_iou_pp.eq(0).all())
