"""Controlled TS4 sampling and recorded-front displacement experiments."""

from collections import deque
from functools import lru_cache
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import torch
import inputs as d
import run as r

ARMS = {"mixed": ("ordered", "mixed"), "velocity": ("base", "velocity")}


def plan(rows, epoch, arm):
    """Use identical update sizes in both sampling arms, even in the tail."""
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["event"], []).append(i)
    events = list(groups)
    np.random.default_rng(r.SEED + epoch).shuffle(events)
    order = [i for e in events for i in groups[e]]
    if arm in ARMS["velocity"]:
        return [[i] for i in order]
    if arm not in ARMS["mixed"]:
        raise ValueError(arm)
    streams = deque(deque(groups[e]) for e in events)
    active, batches = [], []
    while streams or active:
        while streams and len(active) < 4:
            active.append(streams.popleft())
        batches.append([stream.popleft() for stream in active])
        active = [stream for stream in active if stream]
    if arm == "ordered":
        it = iter(order)
        batches = [[next(it) for _ in b] for b in batches]
    if sorted(i for b in batches for i in b) != list(range(len(rows))):
        raise ValueError("Incomplete epoch")
    return batches


def displacement(previous, current, xy):
    """Sparse speed, east and north in km/day at newly observed outer fronts."""
    if (previous & ~current).any():
        raise ValueError("Expected cumulative footprints")
    old = ndi.binary_fill_holes(previous)
    kernel = np.ones((3, 3), bool)
    frontier = (
        current & ~old & ~ndi.binary_erosion(ndi.binary_fill_holes(current), kernel)
    )
    # Match only within the same 8-connected footprint. Ignore isolated new spots.
    components, _ = ndi.label(current, kernel)
    edge = previous & ~ndi.binary_erosion(old, kernel)
    indices, values = [], []
    for code in np.unique(components[frontier]):
        origin = xy[edge & (components == code)]
        if not len(origin):
            continue
        use = frontier & (components == code)
        points = xy[use]
        length, nearest = cKDTree(origin).query(points)
        indices.append(np.flatnonzero(use))
        values.append(np.column_stack((length, points - origin[nearest])))
    if not indices:
        return np.empty(0, "i4"), np.empty((0, 3), "f4")
    return np.concatenate(indices).astype("i4"), np.concatenate(values).astype("f4")


@lru_cache(16)
def footprint(cache, event, k):
    with np.load(cache / event / f"{k:03d}.npz") as m:
        return d.unpack(m["past"])


@lru_cache(None)
def motion(cache, event, k):
    if k < 1 or (d.dates[event][k] - d.dates[event][k - 1]).days != 1:
        raise ValueError("Expected consecutive input dates")
    return displacement(
        footprint(cache, event, k - 1),
        footprint(cache, event, k),
        d.coordinates(event)[0],
    )


class Samples(d.Samples):
    def __init__(self, frame, cache, stats, arm):
        super().__init__(frame, cache, stats, 4)
        self.arm = arm

    def batch_plan(self, epoch):
        return plan(self.rows, epoch, self.arm)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if self.arm == "velocity":
            end = self.rows[index]["target_index"]
            delta = np.zeros((4, 3, d.N, d.N), "f4")
            # Three consecutive input pairs only. Never use the prediction date.
            for j, k in enumerate(range(end - 3, end), 1):
                idx, vectors = motion(self.cache, item["event"], k)
                delta[j].reshape(3, -1)[:, idx] = vectors.T
            item["u"] = np.concatenate((item["u"], delta), axis=1)
        return item


def model_for(arm, weights):
    vit = r.FireViT(4)
    vit.load_state_dict(weights)
    torch.manual_seed(r.SEED)
    model = r.SpreadUNet(vit, temporal_mode="mean", fusion="spatial_gate")
    model.experiment_arm = arm
    if arm == "velocity":
        for block in (model.encoder.full, model.encoder.history[0]):
            layer = block[0]
            # Preserve all shared weights and start at exactly the control function.
            layer.weight = torch.nn.Parameter(
                torch.nn.functional.pad(layer.weight, (0, 0, 0, 0, 0, 0, 0, 3))
            )
            layer.in_channels += 3
    return model
