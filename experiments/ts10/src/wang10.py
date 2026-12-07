"""TS10 adaptations of Wang et al. (2026), DOI 10.1080/15481603.2026.2753383."""

from functools import lru_cache
from pathlib import Path
import time

import d19_clean as g
from d19_clean import check, np, pd
import projected19 as prior
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve()
ARMS = ("convlstm", "patchwise")
SEED = 4211
MEAN = "vit8_u19_b3_mean"


class Cell(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.width = width
        self.gates = nn.Conv2d(inputs + width, 4 * width, 3, padding=1)
        self.peepholes = nn.Parameter(torch.zeros(3, width, 1, 1))

    def forward(self, x, state):
        if state is None:
            h = c = x.new_zeros((len(x), self.width, *x.shape[-2:]))
        else:
            h, c = state
        i, f, a, o = self.gates(torch.cat([x, h], dim=1)).chunk(4, 1)
        wi, wf, wo = self.peepholes.unbind()
        c = (f + wf * c).sigmoid() * c + (i + wi * c).sigmoid() * a.tanh()
        return (o + wo * c).sigmoid() * c.tanh(), c


class Patch(nn.Module):
    """Local spatial softmax and channel gating on the final hidden map."""

    def __init__(self):
        super().__init__()
        self.score = nn.Conv2d(64, 1, 1)
        self.channel = nn.Conv2d(64, 64, 1)

    def forward(self, x):
        # Ratio of box sums avoids materializing B x 64 x 49 x H x W.
        weight = self.score(x).clamp(-30, 30).exp()
        value = x * self.channel(x).sigmoid()
        return F.avg_pool2d(value * weight, 7, 1, 3) / F.avg_pool2d(weight, 7, 1, 3)


class Forecast(nn.Module):
    def __init__(self, arm, inputs):
        super().__init__()
        check(arm in ARMS, "Unknown arm")
        self.inputs = inputs
        self.first = Cell(5 if inputs == "wang5" else 31, 32)
        self.second = Cell(32, 64)
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 1, 1)
        )
        self.patch = Patch() if arm == "patchwise" else nn.Identity()

    def forward(self, v, valid, u, boundary=None):
        # direct31 follows unet27_projected.py with peaks=True.
        if self.inputs == "direct31":
            u = torch.cat([u, v[:, 0], v[:, 1, :, [3, 4, 6, 7]]], dim=2)
        check(u.shape[1] == 10, "Expected ten historical frames")
        low = high = None
        for x in u.unbind(1):
            low = self.first(x, low)
            high = self.second(low[0], high)
        return None, self.decoder(self.patch(high[0]))[:, 0]


@lru_cache(maxsize=160)
def history(folder):
    # Per-process, forward-only memo. Comparisons below also support out-of-order reads.
    return [0, np.full((256, 256), np.iinfo(np.int32).max, dtype=np.int32)]


def features(folder, k):
    import inputs as d

    cursor = history(folder)
    first = cursor[1]
    while cursor[0] <= k:
        j = cursor[0]
        with np.load(folder / f"{j:03d}.npz") as z:
            check(str(z["date"]) == str(d.dates[folder.name][j]), "AF date mismatch")
            af = np.unpackbits(z["labels"][0], axis=-1).astype(bool)
        first[af & (first > j)] = j
        cursor[0] += 1
    a = d.image(folder / f"{k:03d}.npy")
    check(a.shape == (41, 256, 256), "Cache layout mismatch")
    ndvi, speed, angle = a[17], a[20], a[21]
    # Raw NDVI is scaled in the archive. Its scale cancels in train-only min-max.
    fuel = np.where((first > k) & np.isfinite(ndvi), np.maximum(ndvi, 0), 0)
    theta = np.deg2rad(angle)
    ok = (
        np.isfinite(speed)
        & (speed >= 0)
        & np.isfinite(angle)
        & (angle >= 0)
        & (angle <= 360)
    )
    wind = np.stack([-speed * np.sin(theta), -speed * np.cos(theta)])
    wind[:, ~ok] = np.nan
    return fuel, first == k, first < k, wind


def moments(w):
    days = sorted(
        {(q.event, k) for q in w[w.role == "train"].itertuples() for k in q.indices}
    )
    total = np.zeros(2)
    squares = np.zeros(2)
    n = 0
    peak = 0.0
    for i, (event, k) in enumerate(days, 1):
        fuel, _, _, wind = features(g.CACHE / event, k)
        peak = max(peak, float(fuel.max()))
        v = wind[:, np.isfinite(wind).all(0)].astype("f8")
        n += v.shape[1]
        total += v.sum(1)
        squares += (v * v).sum(1)
        if i % 250 == 0:
            print("Training input statistics", i, "/", len(days), flush=True)
    check(n > 0 and peak > 0, "Empty training wind or fuel")
    mu = total / n
    sd = np.sqrt(np.maximum(squares / n - mu**2, 0))
    check((sd > 0).all(), "Constant wind component")
    return dict(
        days=len(days), fuel_max=peak, wind_mean=mu.tolist(), wind_sd=sd.tolist()
    )


class WangData:
    ts = 10

    def __init__(self, rows, stats):
        self.rows = rows.to_dict("records")
        self.cache = g.CACHE
        self.peak = stats["fuel_max"]
        self.mu = np.array(stats["wind_mean"], "f4")[:, None, None]
        self.sd = np.array(stats["wind_sd"], "f4")[:, None, None]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import inputs as d

        q = self.rows[i]
        p = self.cache / q["event"]
        end = q["target_index"]
        check(q["indices"] == tuple(range(end - 10, end)), "Invalid history")
        x = np.empty((10, 5, 256, 256), "f4")
        for j, k in enumerate(q["indices"]):
            u, n, b, wind = features(p, k)
            x[j, 0] = (u / self.peak).clip(0, 1)
            x[j, 1], x[j, 2] = n, b
            x[j, 3:] = np.nan_to_num((wind - self.mu) / self.sd)
        with np.load(p / f"{end-1:03d}.npz") as z:
            check(str(z["date"]) == q["last_input"], "Input mismatch")
            owner, eligible = z["owner"], ~d.unpack(z["past"])
        with np.load(p / f"{end:03d}.npz") as z:
            new = d.unpack(z["new"])
            check(
                str(z["date"]) == q["target_date"]
                and new.sum() == q["nan_zero_positives"]
                and not (new & ~eligible).any(),
                "Target mismatch",
            )
        # v/valid are unused placeholders for the frozen inference adapter.
        return dict(
            event=q["event"],
            date=q["target_date"],
            u=x,
            v=0,
            valid=False,
            owner=owner,
            eligible=eligible,
            new=new,
        )


def datasets(ref, w, inputs, stats):
    if inputs == "direct31":
        return g.datasets(ref, w, g.CACHE, g.GRID["no_gates"], "no_d", None)
    return tuple(WangData(w[w.role == s], stats) for s in ("train", "val", "test_ba"))


def loss_terms(r, model, x):
    _, pred = model(x["v"], x["valid"], x["u"])
    return r.segmentation_loss(pred, x["new"], x["eligible"]), r.boundary_loss(
        pred, x["owner"], x["new"]
    )


def build(arm, inputs):
    torch.manual_seed(SEED)
    return Forecast(arm, inputs)


def probe(ref, w, inputs):
    # The small preflight sample is discarded. It never sets training statistics.
    mini = w.groupby("role", sort=False).head(1)
    stats = moments(mini) if inputs == "wang5" else {}
    sets = datasets(ref, mini, inputs, stats)
    original = g.datasets(ref, mini, g.CACHE, g.GRID["boundary_b3"], "no_d", None)
    for data, control in zip(sets, original):
        sample, old = data[0], control[0]
        for key in ("event", "date", "new", "eligible", "owner"):
            check(np.array_equal(sample[key], old[key]), f"Mismatch in {key}")
        check(np.isfinite(sample["u"]).all(), "Bad features")
    batch = next(iter(ref.r.loader(sets[0])))
    for key in ("v", "u", "valid", "eligible", "owner", "new"):
        if batch[key].ndim >= 3:
            batch[key] = batch[key][..., :48, :48]
    for arm in ARMS:
        model = build(arm, inputs)
        loss = sum(loss_terms(ref.r, model, batch))
        check(torch.isfinite(loss), "Invalid test loss")
        loss.backward()
        for name, p in model.named_parameters():
            check(
                p.grad is not None and torch.isfinite(p.grad).all(), f"Gradient {name}"
            )
        if arm == "patchwise":
            patch = model.patch
            x = torch.randn(1, 64, 9, 11)

            def unfold(t):
                return F.unfold(t, 7, padding=3).reshape(1, -1, 49, 99)

            logits = unfold(patch.score(x)).masked_fill(
                unfold(torch.ones_like(x[:, :1])) == 0, -torch.inf
            )
            z = (unfold(x * patch.channel(x).sigmoid()) * logits.softmax(2)).sum(2)
            torch.testing.assert_close(patch(x).flatten(2), z, atol=2e-6, rtol=1e-5)
        print(
            "PASS",
            arm,
            inputs,
            "CPU forward/backward, parameters",
            sum(p.numel() for p in model.parameters()),
        )


def fit(ref, w, arm, inputs, stats, p, workers, device="cuda", epochs=20):
    r = ref.r
    sets = datasets(ref, w, inputs, stats)
    train, val, test = sets
    model = build(arm, inputs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    ident = (arm, inputs, 10)
    print(
        "TS10",
        arm,
        inputs,
        "parameters",
        sum(v.numel() for v in model.parameters()),
        flush=True,
    )
    last = p / "last.pt"
    history = []
    if last.exists():
        ck = r.load(last)
        check(ck["id"] == ident, "Checkpoint mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        # Best weights are stored in the same atomic checkpoint as the optimizer.
        best = ck["best"]
        del ck
        print("Resuming after epoch", len(history), flush=True)
    with g.parallel_io(ref, sets, device, workers, 1):
        for epoch in range(len(history) + 1, epochs + 1):
            start = time.monotonic()
            model.train()
            totals = torch.zeros(2, device=device)
            for step, batch in enumerate(r.loader(train, epoch), 1):
                x = r.move(batch, device)
                opt.zero_grad(set_to_none=True)
                terms = torch.stack(loss_terms(r, model, x))
                loss = terms.sum()
                check(torch.isfinite(loss), "Nonfinite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                totals += terms.detach()
                if step == 1 or step % 250 == 0:
                    print(
                        f"TS10 {arm} epoch {epoch} step {step}/{len(train)}", flush=True
                    )
            score, cut = r.evaluate(model, val, device, "spread", None)
            check(cut == 0.5 and np.isfinite(score), "Validation failed")
            seg, edge = (totals / len(train)).tolist()
            row = dict(
                epoch=epoch,
                macro_iou=float(score),
                threshold=float(cut),
                loss=seg + edge,
                spread_loss=seg,
                boundary_loss=edge,
                seconds=round(time.monotonic() - start, 1),
            )
            if device == "cuda":
                row["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if not history or score > best["row"]["macro_iou"]:
                best = dict(
                    model={
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                    row=row,
                    id=ident,
                )
            history.append(row)
            r.save(
                dict(
                    id=ident,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    history=history,
                    best=best,
                ),
                last,
            )
            g.atomic(pd.DataFrame(history), p / "history.csv")
            print("TS10", arm, row, flush=True)
        check(
            best["row"] == max(history, key=lambda v: v["macro_iou"]),
            "Selection mismatch",
        )
        g.atomic(pd.DataFrame(history), p / "history.csv")
        r.save(best, p / "best.pt")
        model.load_state_dict(best["model"])
        f = r.evaluate(model, test, device, "spread", 0.5).rename(
            columns={"date": "target_date"}
        )
        f = g.validate(f, w[w.role == "test_ba"])
        g.atomic(f, p / "test.csv")
        ref.data.freeze(p / "selection.json", best["row"])
        print(
            "Completed",
            10,
            arm,
            inputs,
            best["row"]["epoch"],
            prior.metrics(f),
            flush=True,
        )


