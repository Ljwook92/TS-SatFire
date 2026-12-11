"""TS6 Direct27 and Direct31 with temporal mean, B3 gate and boundary loss.

Run --check before --jobs 2 --workers 2. Use --report to rebuild CSVs.
All runs use the archived TS6 input cache and the No D Mean control.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import d19_clean as g
from d19_clean import check, np, pd
import projected19 as prior
import unet27_projected as original
import torch
from torch import nn

HERE = Path(__file__).resolve()
ARMS = ("direct27", "direct31")
MEAN = "vit8_u19_b3_mean"
SPEC = g.GRID["boundary_b3"]


class DirectMean(original.Direct):
    """Same initialization, encoder, B3 skip and decoder as the projected controls."""

    def __init__(self, r, arm, *, boundary=True):
        check(arm in ARMS, "Unknown arm")
        super().__init__(r, 6, peaks=arm == "direct31")
        # Parent forward calls temporal_projection(deep.mean(2)). Identity has
        # no parameters and passes that arithmetic mean through unchanged.
        self.temporal_projection = nn.Identity()
        check(
            not any("projection" in k or "vit" in k for k in self.state_dict()),
            "Unexpected projection or ViT",
        )
        check(
            self.encoder.full[0].in_channels == int(arm[-2:])
            and self.encoder.history[0][0].in_channels == 3
            and self.up256[0].in_channels == 96,
            "Input/B3/decoder mismatch",
        )
        if not boundary:
            del self.encoder.history


def probe(ref, w):
    r = ref.r
    data = g.datasets(ref, w, g.CACHE, SPEC, "no_d", None)[0]
    x = next(iter(r.loader(data)))
    for arm in ARMS:
        net = DirectMean(r, arm).eval()
        # Check the exact tensor reaching the decoder, including peak ordering.
        seen = {}

        def remember(name):
            def hook(module, args, out):
                seen[name] = args[0].detach()

            return hook

        hooks = [
            net.encoder.full[0].register_forward_hook(remember("main")),
            net.encoder.history.register_forward_hook(remember("b3")),
            net.temporal_projection.register_forward_hook(remember("mean")),
        ]
        hooks.append(
            net.encoder.deep.register_forward_hook(
                lambda m, a, z: seen.update(deep=z.detach())
            )
        )
        try:
            seg, edge = original.terms(r, net, x)
        finally:
            for hook in hooks:
                hook.remove()
        torch.testing.assert_close(seen["mean"], seen["deep"].mean(2), rtol=0, atol=0)
        torch.testing.assert_close(seen["b3"], x["boundary"].transpose(1, 2))
        main = seen["main"].transpose(1, 2)
        torch.testing.assert_close(main[:, :, :19], x["u"])
        torch.testing.assert_close(main[:, :, 19:27], x["v"][:, 0])
        if net.peaks:
            torch.testing.assert_close(
                main[:, :, 27:],
                x["v"][:, 1].index_select(2, torch.tensor([3, 4, 6, 7])),
            )
        check(torch.isfinite(seg + edge), "Invalid loss")
        (seg + edge).backward()
        grads = [
            net.encoder.history[-1].weight.grad,
            net.encoder.full[0].weight.grad[:, 19:27],
        ]
        if net.peaks:
            grads.append(net.encoder.full[0].weight.grad[:, 27:])
        for grad in grads:
            check(
                grad is not None
                and torch.isfinite(grad).all()
                and grad.abs().sum() > 0,
                "Missing gate or satellite gradient",
            )
        print(
            "PASS",
            arm,
            "256x256 Mean, B3, inputs and gradients. Spread / boundary",
            seg.item(),
            edge.item(),
            "parameters",
            sum(q.numel() for q in net.parameters()),
            flush=True,
        )
        del net, seg, edge, main, grads


def fit(ref, w, arm, p, workers, device="cuda", epochs=20, *, boundary=True):
    r = ref.r
    spec = SPEC if boundary else g.GRID["no_gates"]
    sets = g.datasets(ref, w, g.CACHE, spec, "no_d", None)
    train, val, test = sets
    model = DirectMean(r, arm, boundary=boundary).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    ident = (arm, "mean_b3_loss" if boundary else "mean_no_gate_loss", 6)
    print(
        "TS6",
        arm,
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
                terms = torch.stack(original.terms(r, model, x))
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
                        f"TS6 {arm} epoch {epoch} step {step}/{len(train)}", flush=True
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
            print("TS6", arm, row, flush=True)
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
            6,
            arm,
            best["row"]["epoch"],
            prior.metrics(f),
            flush=True,
        )


def sources():
    g.configure(6)
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    prior.audit(w, 6)
    test = w[w.role == "test_ba"]
    check(
        test.event.nunique() == 24 and test.nan_zero_positives.sum() == 43926,
        "Wrong TS6 targets",
    )
    check(
        ref.r.SEED == 4211
        and [s.split()[-1] for s in ref.d.B_NAMES]
        == ["distance_km", "recent_distance_km", "new_record"],
        "Unexpected reference",
    )
    folder = g.folder(6, "boundary_b3", "no_d")
    settings = g.read(folder / "settings.json")
    check(
        all(settings[k] == cfg[k] for k in ("seed", "cache", "stats", "code"))
        and settings["architecture"] == "boundary_b3"
        and settings["temporal"] == "mean"
        and settings["history"] == 3
        and settings["boundary_loss"]
        and settings["eligible_mask"]
        and settings["variant"] == "no_d"
        and settings["vit_predictors"] == 8,
        "Incompatible Mean reference settings",
    )
    result, sel = g.scored(folder, test, "boundary_only", "mean")
    metrics = prior.metrics(result)
    check(
        sel["epoch"] == 16
        and (metrics["tp"], metrics["fp"], metrics["fn"]) == (18610, 32479, 25316)
        and abs(metrics["macro_iou"] - 0.40929873334147865) < 1e-8,
        "Wrong Mean control",
    )
    cfg.update(
        script=g.sha(HERE),
        engine=g.sha(Path(g.__file__)),
        metrics=g.sha(Path(prior.__file__)),
        windows=g.sha(g.SRC[6] / "spread_windows.csv"),
        control=g.sha(folder / "test.csv"),
        direct_source=g.sha(Path(original.__file__)),
        temporal="mean",
        history=3,
        boundary_loss=True,
        eligible_mask=True,
        vit=False,
        detection_loss=False,
        spatial_gate=False,
        ts=6,
        epochs=20,
        threshold=0.5,
        lr=1e-4,
        weight_decay=0.01,
        batch=1,
        loss="eligible BCE + Dice + boundary",
        torch=str(torch.__version__),
    )
    print(
        "TS6 train/val/test",
        g.COUNTS[6],
        "24 test fires, 43926 positives. Mean IoU",
        metrics["macro_iou"],
        flush=True,
    )
    return ref, w, cfg, (result, sel)


def report(p, w, control, epochs=20):
    rows, by_event = [], []
    for arm in (*ARMS, MEAN):
        if arm == MEAN:
            f, sel = control
        else:
            sub = p / arm
            sel = g.read(sub / "selection.json")
            h = g.frame(sub / "history.csv")
            check(
                h.epoch.tolist() == list(range(1, epochs + 1))
                and h.threshold.eq(0.5).all()
                and sel["threshold"] == 0.5
                and sel["epoch"] == h.loc[h.macro_iou.idxmax(), "epoch"],
                "Invalid selection",
            )
            f = g.validate(g.frame(sub / "test.csv"), w[w.role == "test_ba"])
        for cohort, z in [
            ("source_order", f),
            ("source_order_growth", f[f.tp + f.fn > 0]),
        ]:
            meta = dict(
                ts=6,
                arm=arm,
                temporal="mean",
                boundary_loss=True,
                history=3,
                cohort=cohort,
                epoch=sel["epoch"],
                threshold=0.5,
            )
            rows.append(dict(**meta, **prior.metrics(z)))
            for event, q in z.groupby("event"):
                by_event.append(dict(**meta, event=event, **prior.metrics(q)))
    table = pd.DataFrame(rows)
    for metric in ("macro_iou", "macro_f1"):
        for arm in ARMS:
            base = table[table.arm == arm].set_index("cohort")[metric]
            table[f"{metric}_vs_{arm}_pp"] = 100 * (
                table[metric] - table.cohort.map(base)
            )
    g.atomic(pd.DataFrame(by_event), p / "events.csv")
    g.atomic(table, p / "comparison.csv")
    print(table.to_string(index=False), flush=True)
    print("Results", p / "comparison.csv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ts", type=int, choices=[6], default=6)
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=2)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true")
    options.add_argument("--report", action="store_true")
    options.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    check(args.workers >= 0, "Invalid workers")
    ref, w, cfg, control = sources()
    p = g.ROOT / "direct-b3-loss-mean-fixed05-v1" / "ts6"
    if args.check:
        probe(ref, w)
        print("Read-only checks passed. CUDA available:", torch.cuda.is_available())
        return
    if args.report:
        check(g.read(p / "settings.json") == cfg, "Settings mismatch")
        report(p, w, control)
        return
    check(torch.cuda.is_available(), "CUDA required for training")
    p.mkdir(exist_ok=True, parents=True)
    if args.worker:
        arm = args.worker
        sub = p / arm
        sub.mkdir(exist_ok=True)
        with (sub / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check(g.read(p / "settings.json") == cfg, "Worker configuration changed")
            ref.data.freeze(
                sub / "settings.json",
                dict(**cfg, arm=arm, channels=int(arm[-2:]), peaks=arm == "direct31"),
            )
            if not (sub / "selection.json").exists():
                fit(ref, w, arm, sub, args.workers)
            else:
                print("Reuse", sub)
        return

    def launch(arm):
        log = p / f"{arm}.log"
        print("Starting", arm, log, flush=True)
        cmd = [
            sys.executable,
            "-u",
            str(HERE),
            "--worker",
            arm,
            "--workers",
            str(args.workers),
        ]
        with log.open("a") as out:
            status = subprocess.run(
                cmd, stdout=out, stderr=subprocess.STDOUT
            ).returncode
        check(
            status == 0, f"{arm} failed. Inspect {log}. For OOM, retry with --jobs 1."
        )
        print("Finished", arm, flush=True)

    with (p / "schedule.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(p / "settings.json", cfg)
        print(
            "GPU",
            torch.cuda.get_device_name(0),
            "jobs",
            args.jobs,
            "workers per job",
            args.workers,
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(launch, ARMS))
        report(p, w, control)


if __name__ == "__main__":
    main()
