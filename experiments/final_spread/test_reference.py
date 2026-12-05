"""CPU checks for the reference file loops, masked scores and model interface."""

import unittest
import torch
import numpy as np
import ref_data as data
import reference as ref
import run as r


class ReferenceTests(unittest.TestCase):
    def test_tail(self):
        self.assertEqual(
            list(data.detection_indices(10, 4, True)),
            [(0, 1, 2, 3), (4, 5, 6, 7), (6, 7, 8, 9)],
        )
        train = list(data.detection_indices(10, 4, False))
        self.assertEqual(len(train), 10)
        self.assertEqual(train.count((6, 7, 8, 9)), 4)
        self.assertEqual(list(data.detection_indices(3, 4, False)), [(2, 0, 1, 2)] * 3)
        self.assertEqual(list(data.detection_indices(0, 6, False)), [])
        for t in data.LENGTHS:
            for n in range(3, 100):
                for test in (False, True):
                    expected = []
                    files = list(range(n))
                    for i in range(0, n, t if test else 1):
                        if i + t >= n:
                            i = n - t
                        expected.append(tuple(files[i + j] for j in range(t)))
                    self.assertEqual(list(data.detection_indices(n, t, test)), expected)

    def test_all_slots(self):
        torch.set_num_threads(2)
        with torch.no_grad():
            for t in data.LENGTHS:
                vit = r.FireViT(t).eval()
                v = torch.randn(1, 2, t, 13, 256, 256)
                valid = torch.ones(1, 2, t, 256, 256, dtype=torch.bool)
                all_z, f = vit(v, valid, all_slots=True)
                self.assertEqual(tuple(all_z.shape), (1, 2, t, 256, 256))
                last, g = vit(v, valid)
                torch.testing.assert_close(last, all_z[:, :, -1])
                torch.testing.assert_close(f, g)
                self.assertEqual(ref.joint(vit, "full").fusion, "spatial_gate")

    @torch.no_grad()
    def test_spread_receives_both_probabilities_without_labels(self):
        torch.set_num_threads(2)
        for t in data.LENGTHS:
            net = ref.joint(r.FireViT(t), "full").eval()
            x = dict(
                v=torch.randn(1, 2, t, 13, 256, 256),
                valid=torch.ones(1, 2, t, 256, 256, dtype=torch.bool),
                u=torch.randn(1, t, 24, 256, 256),
            )
            captured = []
            hook = net.up256.register_forward_pre_hook(
                lambda module, args: captured.append(args[0][:, -2:].clone())
            )
            aux, spread = r.infer(net, x, "spread")
            hook.remove()
            self.assertEqual(tuple(spread.shape), (1, 256, 256))
            self.assertEqual(tuple(aux.shape), (1, 2, 256, 256))
            torch.testing.assert_close(captured[0], aux.sigmoid())
            self.assertFalse(torch.equal(captured[0][:, 0], captured[0][:, 1]))

    def test_empty(self):
        ok = np.zeros(3, bool)
        self.assertEqual(r.counts(np.ones(3), ok, ok, 0.5)["iou"], 1.0)
        self.assertEqual(r.counts(np.ones(3), ok, ~ok, 0.5)["iou"], 0.0)

    def test_thermal_stream(self):
        x = np.zeros((4, 17, 2, 2), "f4")
        x[:, 13:17] = 3
        daily, peak = data.split_v(x)
        self.assertEqual(daily.sum(), 0)
        np.testing.assert_array_equal(peak[:, data.THERMAL], x[:, 13:17])
        self.assertEqual(peak[:, [0, 1, 2, 5]].sum(), 0)


if __name__ == "__main__":
    unittest.main()
