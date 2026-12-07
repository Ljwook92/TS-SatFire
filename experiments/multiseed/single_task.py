"""TS6 FireViBE AF-only and BA-only detection-branch ablations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
import run_seeds as base
from run_seeds import g, check, np, pd, torch, prior
from torch import nn
from torch.nn import functional as F

ROOT = g.ROOT / "firevibe-ts6-single-v1"
HERE = Path(__file__).resolve()
ARMS = {"af_only": 0, "ba_only": 1}
SPEC = g.GRID["boundary_b3"]
PRE = 30
EPOCHS = 20


class Only:
    """Keep the selected natural view. The other target is always unknown."""

    def __init__(self, ds, j):
        self.ds, self.j = ds, j
        self.rows, self.ts = ds.rows, ds.ts

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x = self.ds[i]
        for key in ("v", "valid"):
            x[key] = x[key][self.j].copy()
        for key in ("known", "y"):
            x[key] = x[key].copy()
            x[key][1 - self.j] = 0
        return x


class Branch(nn.Module):
    def __init__(self, j):
        super().__init__()
        self.length = 6
        self.j = j
        # Instantiate in exactly the original order, then retain one branch.
        old = g.vit8(6)
        self.patch, self.position, self.day, self.blocks = (
            old.patch,
            old.position,
            old.day,
            old.blocks,
        )
        self.head = old.heads[j]
        if not j:
            self.refine = old.refine

    def forward(self, v, valid, all_slots=False):
        b, t, c, h, w = v.shape
        check((t, c, h, w) == (6, 8, 256, 256), "Expected a single TS6 view")
        mask = (
            F.max_pool2d(valid.float().reshape(-1, 1, h, w), 4).reshape(b, t, 64, 64)
            > 0
        )
        z = (
            self.patch(v.reshape(-1, c, h, w))
            .permute(0, 2, 3, 1)
            .reshape(b, t, 64, 64, 32)
        )
        z = (z + self.position + self.day) * mask.unsqueeze(-1)
        for block in self.blocks:
            z = block(z, mask)
        days = slice(None) if all_slots else slice(-1, None)
        z = z[:, days]
        if not self.j:
            z = self.refine(z, mask[:, days])
        low = z.permute(0, 1, 4, 2, 3)
        hi = F.interpolate(
            low.flatten(0, 1), scale_factor=4, mode="bilinear", align_corners=False
        )
        logits = self.head(torch.cat((hi, v[:, days].flatten(0, 1)), 1)).reshape(
            b, -1, h, w
        )
        # Reference detection loss expects two slots. The placeholder is masked
        # out of the loss and NEVER enters the spread probability or feature path.
        pair = [torch.zeros_like(logits), torch.zeros_like(logits)]
        pair[self.j] = logits
        aux = torch.stack(pair, 1)
        return aux if all_slots else aux[:, :, 0], low[:, -1]


class Spread(nn.Module):
    temporal_mode = "mean"

    def __init__(self, ref, vit, arm):
        super().__init__()
        self.experiment_arm = arm
        self.vit = vit
        j = vit.j
        src = g.build(ref, SPEC, g.vit8(6).state_dict(), "no_d")
        self.encoder, self.projection = src.encoder, src.projection
        self.up128, self.up256, self.output = src.up128, src.up256, src.output
        # Match the corresponding columns in the B3 model at initialization.
        for layer, idx in [
            (self.projection, list(range(32 * j, 32 * (j + 1)))),
            (self.up256[0], list(range(96)) + [96 + j]),
        ]:
            layer.weight = nn.Parameter(layer.weight[:, idx].detach().clone())
            layer.in_channels = len(idx)

    def forward(self, v, valid, u, b):
        aux, x = self.vit(v, valid)
        deep, mid, skip = self.encoder(u, b)
        z = deep.mean(2) + self.projection(x)

        def up(a):
            return F.interpolate(
                a, scale_factor=2, mode="bilinear", align_corners=False
            )

        half = self.up128(torch.cat([up(z), mid], 1))
        prob = aux[:, self.vit.j : self.vit.j + 1].sigmoid()
        high = self.up256(torch.cat([up(half), skip, prob], 1))
        return aux, self.output(high)[:, 0]


def detection(det, j):
    stats = np.load(g.CACHE / "stats.npy")
    return tuple(
        Only(g.Detection8(det[det.role == s], g.CACHE, stats), j)
        for s in ("train", "val")
    )


def spread(ref, w, j):
    return tuple(Only(x, j) for x in g.datasets(ref, w, g.CACHE, SPEC, "no_d", None))


def pretrain(ref, model, det, p, device, workers):
    r = ref.r
    p.mkdir(exist_ok=True)
    model.to(device)
    task = ("AF", "BA")[model.j]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    history = []
    last = p / "last.pt"
    if last.exists():
        ck = r.load(last)
        check(ck["task"] == task, "Wrong saved detection task")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history, best = ck["history"], ck["best"]
        del ck
    sets = detection(det, model.j)
    with g.parallel_io(ref, sets, device, workers, 1):
        for ep in range(len(history) + 1, PRE + 1):
            model.train()
            total = 0.0
            for i, batch in enumerate(r.loader(sets[0], ep), 1):
                x = r.move(batch, device)
                opt.zero_grad(set_to_none=True)
                logits = model(x["v"], x["valid"], all_slots=True)[0]
                loss = r.detection_loss(logits, x)
                check(torch.isfinite(loss), "Nonfinite pretraining loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += loss.item()
                if i == 1 or i % 500 == 0:
                    print(task, "pretrain", ep, i, "/", len(sets[0]), flush=True)
            scored = ref.detection(model, sets[1], device, [task])
            score = float(scored[scored.known > 0].groupby("event").iou.mean().mean())
            check(np.isfinite(score), "No valid validation slots for " + task)
            row = dict(epoch=ep, task=task, macro_iou=score, loss=total / len(sets[0]))
            if not history or score > best["row"]["macro_iou"]:
                best = dict(
                    row=row,
                    model={
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                )
            history.append(row)
            r.save(
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    history=history,
                    best=best,
                    task=task,
                ),
                last,
            )
            g.atomic(pd.DataFrame(history), p / "history.csv")
            print("Pretrain", row, flush=True)
    check(
        len(history) == PRE
        and best["row"] == max(history, key=lambda q: q["macro_iou"]),
        "Bad pretrain selection",
    )
    g.atomic(pd.DataFrame(history), p / "history.csv")
    r.save(best, p / "best.pt")
    ref.data.freeze(p / "selection.json", best["row"])
    model.load_state_dict(best["model"])
    return model


def train(ref, cfg, w, arm, seed, workers, device="cuda"):
    j = ARMS[arm]
    base.seed_all(ref, seed)
    p = ROOT / str(seed) / arm
    p.mkdir(exist_ok=True, parents=True)
    meta = dict(
        cfg,
        seed=seed,
        model=arm,
        branch_code=g.sha(HERE),
        pretrain=PRE,
        epochs=EPOCHS,
        history=3,
        boundary_loss=True,
        temporal="mean",
        eligible=True,
    )
    with (p / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(p / "settings.json", meta)
        if (p / "metrics.csv").exists():
            print("Already complete", p)
            return
        det = g.detection_rows(ref, w)
        vit = pretrain(ref, Branch(j), det, p / "vit", device, workers)
        net = Spread(ref, vit, arm)
        sets = spread(ref, w, j)
        r = ref.r
        rows = []
        with g.parallel_io(ref, sets, device, workers, 1):
            sel = r.fit(net, sets[0], sets[1], device, "spread", p, EPOCHS)
            check(sel["threshold"] == 0.5 and sel["mode"] == arm, "Bad selection")
            ref.data.freeze(p / "selection.json", sel)
            for tag in ("best", "last"):
                ck = r.load(p / (tag + ".pt"))
                ep = sel["epoch"] if tag == "best" else EPOCHS
                check(
                    ck["mode"] == arm
                    and (ck["epoch"] if tag == "best" else ck["history"][-1]["epoch"])
                    == ep,
                    "Wrong checkpoint",
                )
                net.load_state_dict(ck["model"])
                for split, data in zip(("val", "test_ba"), sets[1:]):
                    f = r.evaluate(net, data, device, "spread", 0.5).rename(
                        columns={"date": "target_date"}
                    )
                    f = g.validate(f, w[w.role == split])
                    g.atomic(f, p / f"{tag}_{split}.csv")
                    for name, z in (("all", f), ("growth", f[f.tp + f.fn > 0])):
                        row = dict(
                            seed=seed,
                            arm=arm,
                            checkpoint=tag,
                            epoch=ep,
                            split=split,
                            cohort=name,
                            threshold=0.5,
                            **prior.metrics(z),
                        )
                        row["empty_prediction"] = row["tp"] + row["fp"] == 0
                        rows.append(row)
                        print("Metric", row, flush=True)
        g.atomic(pd.DataFrame(rows), p / "metrics.csv")
        print("Completed", seed, arm, flush=True)


def probe(ref, w, arm):
    j = ARMS[arm]
    base.seed_all(ref, 4212)
    model = Branch(j).eval()
    torch.manual_seed(4212)
    both = g.vit8(6).eval()
    det = g.detection_rows(ref, w)
    ds = detection(det, j)[0]
    sample = next(iter(ref.r.loader(ds)))
    raw = next(iter(ref.r.loader(ds.ds)))
    check(not sample["known"][:, 1 - j].any(), "Inactive labels retained")
    with torch.no_grad():
        y, z = both(raw["v"], raw["valid"], all_slots=True)
        a, b = model(sample["v"], sample["valid"], all_slots=True)
        torch.testing.assert_close(a[:, j], y[:, j], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(b, z[:, 32 * j : 32 * (j + 1)], atol=1e-4, rtol=1e-4)
    net = Spread(ref, model, arm)
    x = next(iter(ref.r.loader(spread(ref, w, j)[0])))
    a, pred = net(x["v"], x["valid"], x["u"], x["boundary"])
    check(
        net.up256[0].in_channels == 97
        and net.projection.in_channels == 32
        and not x["known"][:, 1 - j].any(),
        "Invalid input paths",
    )
    loss = (
        ref.r.segmentation_loss(pred, x["new"], x["eligible"])
        + ref.r.boundary_loss(pred, x["owner"], x["new"])
        + 0.25 * ref.r.detection_loss(a, x)
    )
    loss.backward()
    for p in (model.patch.weight, model.head[0].weight, net.encoder.history[-1].weight):
        check(p.grad is not None and torch.isfinite(p.grad).all(), "Missing gradient")
    print(
        "PASS",
        arm,
        "one view, one head, matched initialization, B3 and spread gradients",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--worker", type=int, choices=base.SEEDS)
    args = ap.parse_args()
    check(1 <= args.jobs <= 5 and args.workers >= 0, "Invalid jobs/workers")
    arm = args.arm
    ref, cfg, w = base.setup()
    print(
        "TS6",
        arm,
        "spread 1519/200/710 | 24 fires | 43926 positives | threshold 0.5",
        flush=True,
    )
    if args.check:
        probe(ref, w, arm)
        return
    check(torch.cuda.is_available(), "CUDA required for training")
    if args.worker is not None:
        train(ref, cfg, w, arm, args.worker, args.workers)
        return
    ROOT.mkdir(parents=True, exist_ok=True)

    def run(s):
        log = ROOT / f"{s}-{arm}.log"
        print("Starting", s, arm, log, flush=True)
        with log.open("a") as fh:
            status = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(HERE),
                    arm,
                    "--worker",
                    str(s),
                    "--workers",
                    str(args.workers),
                ],
                stdout=fh,
                stderr=subprocess.STDOUT,
            ).returncode
        print("Failed" if status else "Finished", s, arm, log, flush=True)
        return status

    with (ROOT / f"{arm}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run, base.SEEDS))
        check(not any(results), "See failed seed logs and relaunch to resume")
    print("Queue complete", arm, flush=True)
    with (ROOT / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = [ROOT / str(s) / a / "metrics.csv" for s in base.SEEDS for a in ARMS]
        print(
            "Single tasks complete",
            sum(p.exists() for p in files),
            "/",
            len(files),
            flush=True,
        )
        if all(p.exists() for p in files):
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(HERE.with_name("paired_fire.py")),
                    "--include-single",
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
