"""Standalone AF, BA and spread retraining for the TS6 comparison."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import product
from pathlib import Path
import random
import subprocess
import sys

import train as base
import ablation as protocol
import baseline_models as bm
from train import g, check, torch, np, pd, SEEDS, EPOCHS

HERE = Path(__file__).resolve()
OLD = g.ROOT / "vibe-net-ts6-zhao-three-v1"
OUT = g.ROOT / "vibe-net-ts6-zhao-three-v2"
DETECTION = g.ROOT / "vibe-net-ts6-zhao-three-v3"
V2_SCRIPT = "9691737f27bf16efc468837113dfa58abd6c2af95dd635cecb29ac8c929bf498"
OLD_SCRIPT = "f7621bf7d784b7148b903d87e3b6a7df269a9cea64e0b75d31033317d96ed834"
UNETR_COUNTS = {"af": 34806506, "ba": 34806506, "pred": 36693434}
MODELS = ("unet3d", "attunet3d", "unetr3d")
TASKS = ("pred", "af", "ba")
EXPECTED = {"pred": (24, 710), "af": (17, 34), "ba": (20, 124)}


def build(arm, task):
    from spatial_models.unet import UNet
    from spatial_models.attentionunet import AttentionUnet
    from spatial_models.unetr.unetr import UNETR

    args = dict(spatial_dims=3, in_channels=27 if task == "pred" else 8, out_channels=2)
    if arm == "unetr3d":
        # Zhao et al. (2025), p. 8. Table 3 corresponds to eight input bands.
        model = UNETR(
            **args,
            img_size=(6, 256, 256),
            norm_name="batch",
            feature_size=36,
            patch_size=(1, 16, 16),
            hidden_size=384,
            mlp_dim=1536,
        )
        count = sum(v.numel() for v in model.parameters() if v.requires_grad)
        check(
            count == UNETR_COUNTS[task], f"Unexpected UNETR-3D size for {task}: {count}"
        )
        return model
    return {"unet3d": UNet, "attunet3d": AttentionUnet}[arm](
        **args, channels=(64, 128, 256, 512, 1024), strides=(1, 2, 2)
    )


def detection_validation(det):
    # The reference generator clamps multiple tail starts to the same TS6 window.
    # Count the identical window once per fire in validation only.
    val = det[det.role.eq("val")]
    unique = val.drop_duplicates(["event", "indices"])
    check(
        len(val) == 278
        and len(unique) == 213
        and unique.event.nunique() == 13
        and not unique.duplicated(["event", "last_input"]).any(),
        "Unexpected validation dates or TS6 input indices",
    )
    return unique


def datasets(ref, w, task):
    if task == "pred":
        sets = protocol.datasets(w, "no_gates")
        base.check_mask(ref, sets)
        return sets
    det = g.detection_rows(ref, w)
    path = g.SRC[6] / "detection_windows.csv"
    check(
        g.sha(path) == g.read(protocol.FINAL / "inputs.json")["detection"],
        "Detection manifest changed",
    )
    d = g.frame(path)
    test = d[d.ts.eq(6) & d.role.eq("test_" + task)].copy()
    test["indices"] = test.indices.map(ast.literal_eval)
    check(len(test) == (34 if task == "af" else 153), "Wrong detection windows")
    stats = np.load(protocol.FINAL / "stats.npy")
    check(
        np.array_equal(stats[:, :26], np.load(g.CACHE / "stats.npy")[:, :26]),
        "VIIRS statistics",
    )
    return tuple(
        g.Detection8(rows, g.CACHE, stats)
        for rows in (det[det.role == "train"], detection_validation(det), test)
    )


def labeled(b, task):
    return task == "pred" or bool(b["known"][:, int(task == "ba")].any())


def forward(model, x, task):
    if task == "pred":
        a = torch.cat([x["v"][:, 0], x["u"]], 2)
        y, ok = x["new"], x["eligible"]
        check(ok.all(), "Unexpected spread mask")
    else:
        j = 0 if task == "af" else 1
        a, y, ok = (x[k][:, j] for k in ("v", "y", "known"))
    z = model(a.transpose(1, 2).contiguous())[:, 1].float()
    if task == "pred":
        z = z.mean(1)
    check(z.shape == y.shape == ok.shape, "Task shape mismatch")
    return z, y, ok


@torch.inference_mode()
def evaluate(r, model, data, task, device):
    model.eval()
    rows = []
    for b in r.loader(data):
        z, y, ok = forward(model, r.move(b, device), task)
        if task != "pred":
            z, y, ok = (v[:, -1] for v in (z, y, ok))
        if ok.any():
            counts = r.counts(
                z[0].sigmoid().cpu().numpy(),
                y[0].cpu().numpy(),
                ok[0].cpu().numpy(),
                0.5,
            )
            rows.append(dict(event=b["event"][0], target_date=b["date"][0], **counts))
    f = pd.DataFrame(rows)
    check(len(f) > 0 and not f.duplicated(g.KEY).any(), "Invalid event dates")
    return f


def metrics(f):
    return f.groupby("event")[["iou", "f1"]].mean().mean() * 100


def validate(f, task, w):
    check(
        (f.event.nunique(), len(f)) == EXPECTED[task] and not f.duplicated(g.KEY).any(),
        "Unexpected test cohort",
    )
    if task == "pred":
        return g.validate(f, w[w.role.eq("test_ba")])
    return f


def fit(ref, w, sets, model, p, task, workers, device="cuda"):
    r = ref.r
    train, val, test = sets
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    history = []
    last = p / "last.pt"
    if last.exists():
        ck = r.load(last)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history, best = ck["history"], ck["best"]
        del ck
        print("Resuming after epoch", len(history))
    with g.parallel_io(ref, sets, device, workers, 1):
        for epoch in range(len(history) + 1, EPOCHS + 1):
            model.train()
            total = 0.0
            used = 0
            for i, b in enumerate(r.loader(train, epoch), 1):
                if not labeled(b, task):
                    continue
                opt.zero_grad(set_to_none=True)
                z, y, ok = forward(model, r.move(b, device), task)
                loss = r.segmentation_loss(z, y, ok)
                check(torch.isfinite(loss), "Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += loss.item()
                used += 1
                if i == 1 or i % 250 == 0:
                    print(task, epoch, i, "/", len(train), flush=True)
            score = float(metrics(evaluate(r, model, val, task, device)).iou)
            check(np.isfinite(score) and used > 0, "Invalid epoch")
            row = dict(epoch=epoch, loss=total / used, iou=score, threshold=0.5)
            if not history or score > best["row"]["iou"]:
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
                ),
                last,
            )
            g.atomic(pd.DataFrame(history), p / "history.csv")
            print(task, row, flush=True)
        check(best["row"] == max(history, key=lambda v: v["iou"]), "Selection mismatch")
        g.atomic(pd.DataFrame(history), p / "history.csv")
        r.save(best, p / "best.pt")
        model.load_state_dict(best["model"])
        f = validate(evaluate(r, model, test, task, device), task, w)
        ref.data.freeze(p / "selection.json", best["row"])
        g.atomic(f, p / "test.csv")


def folder(arm, task, s):
    if task in ("af", "ba"):
        return DETECTION / arm / task / str(s)
    old = OLD / arm / task / str(s)
    if arm != "unetr3d" and (old / "settings.json").exists():
        return old
    return OUT / arm / task / str(s)


def settings(cfg, arm, task, s):
    legacy = bm.LEGACY / "spatial_models"
    config = dict(
        arm=arm,
        task=task,
        seed=s,
        ts=6,
        epochs=EPOCHS,
        base=cfg,
        stats=g.sha(protocol.FINAL / "stats.npy"),
        manifest=g.sha(
            g.SRC[6]
            / ("spread_windows.csv" if task == "pred" else "detection_windows.csv")
        ),
        scripts={
            str(path.relative_to(HERE.parents[2])): g.sha(path)
            for path in [
                HERE,
                Path(protocol.__file__),
                Path(base.__file__),
                Path(g.__file__),
                legacy / "unet.py",
                legacy / "attentionunet.py",
                *sorted((legacy / "unetr").rglob("*.py")),
            ]
        },
    )

    if task in ("af", "ba"):
        config["validation"] = "unique_event_indices_213"
    if arm == "unetr3d":
        config.update(
            feature_size=36, hidden_size=384, mlp_dim=1536, patch_size=[1, 16, 16]
        )
    return config


def verify_settings(p, expected):
    saved = g.read(p / "settings.json")
    key = str(HERE.relative_to(HERE.parents[2]))
    if (
        p.is_relative_to(OUT)
        and expected["task"] == "pred"
        and saved["scripts"][key] == V2_SCRIPT
    ):
        # Pred training, selection and test paths are unchanged.
        expected["scripts"][key] = V2_SCRIPT
    if p.is_relative_to(OLD):
        check(expected["arm"] != "unetr3d", "Incompatible v1 UNETR")
        # Only the two unchanged CNNs from commit def9002 may resume in place.
        expected["scripts"][str(HERE.relative_to(HERE.parents[2]))] = OLD_SCRIPT
    check(saved == expected, f"Settings changed in {p}")


def worker(ref, cfg, w, arm, task, s, workers):
    p = folder(arm, task, s)
    p.mkdir(parents=True, exist_ok=True)
    with (p / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.r.SEED = s
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        model = build(arm, task)
        params = sum(v.numel() for v in model.parameters() if v.requires_grad)
        expected = dict(settings(cfg, arm, task, s), parameters=params)
        if (p / "settings.json").exists():
            verify_settings(p, expected)
        else:
            ref.data.freeze(p / "settings.json", expected)
        if not (p / "test.csv").exists():
            print(arm, task, s, params, "parameters")
            fit(ref, w, datasets(ref, w, task), model.cuda(), p, task, workers)
        print(
            "Complete",
            arm,
            task,
            s,
            metrics(validate(g.frame(p / "test.csv"), task, w)).to_dict(),
        )


def report(cfg, w, runs):
    rows = []
    keys = {}
    for arm, task, s in runs:
        p = folder(arm, task, s)
        if not (p / "test.csv").exists():
            continue
        info = g.read(p / "settings.json")
        params = info.pop("parameters")
        verify_settings(p, dict(settings(cfg, arm, task, s), parameters=params))
        if arm == "unetr3d":
            check(params == UNETR_COUNTS[task], "Wrong UNETR parameter count")
        hist = g.frame(p / "history.csv")
        epoch = g.read(p / "selection.json")["epoch"]
        check(
            hist.epoch.tolist() == list(range(1, EPOCHS + 1))
            and epoch == int(hist.loc[hist.iou.idxmax(), "epoch"]),
            "Validation selection",
        )
        f = validate(g.frame(p / "test.csv"), task, w)
        ids = set(zip(f.event, f.target_date))
        check(keys.setdefault(task, ids) == ids, "Test cohort differs between runs")
        rows.append(
            dict(
                model=arm,
                task=task,
                seed=s,
                parameters=params,
                epoch=epoch,
                **metrics(f).to_dict(),
            )
        )
    print("Complete", len(rows), "/", len(runs))
    if rows:
        df = pd.DataFrame(rows)
        means = (
            df.groupby(["model", "task", "parameters"])
            .agg(n=("seed", "size"), iou=("iou", "mean"), f1=("f1", "mean"))
            .reset_index()
        )
        print(means.round(4).to_string(index=False))
        if len(rows) == len(runs) and set(runs) == set(product(MODELS, TASKS, SEEDS)):
            DETECTION.mkdir(parents=True, exist_ok=True)
            g.atomic(df, DETECTION / "by_seed.csv")
            g.atomic(means, DETECTION / "means.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "all", "report", "worker"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    runs = list(product(a.models, a.tasks, a.seeds))
    check(
        len(runs) == len(set(runs)) and a.jobs > 0 and a.workers >= 0, "Invalid options"
    )
    ref, cfg, w = protocol.setup(6)
    if a.action in ("check", "all", "report") and set(a.tasks).intersection(
        {"af", "ba"}
    ):
        val = detection_validation(g.detection_rows(ref, w))
        print(
            "PASS AF/BA validation",
            len(val),
            "unique TS6 windows across",
            val.event.nunique(),
            "fires",
        )
    if a.action == "report":
        return report(cfg, w, runs)
    check(torch.cuda.is_available(), "CUDA required")
    if a.action == "worker":
        check(len(runs) == 1, "Expected one run")
        return worker(ref, cfg, w, *runs[0], a.workers)
    if a.action == "check":
        for task in a.tasks:
            sets = datasets(ref, w, task)
            b = ref.r.move(
                next(b for b in ref.r.loader(sets[0], 1) if labeled(b, task)), "cuda"
            )
            for arm in a.models:
                m = build(arm, task).cuda()
                loss = ref.r.segmentation_loss(*forward(m, b, task))
                check(torch.isfinite(loss), "Invalid loss")
                loss.backward()
                print(
                    "PASS",
                    arm,
                    task,
                    sum(v.numel() for v in m.parameters()),
                    "parameters",
                )
                del m, loss
                torch.cuda.empty_cache()
        return

    def launch(run):
        arm, task, s = run
        p = folder(*run)
        if (p / "test.csv").exists():
            return 0
        p.mkdir(parents=True, exist_ok=True)
        print("Starting", p / "train.log", flush=True)
        with (p / "train.log").open("a") as log:
            rc = subprocess.call(
                [
                    sys.executable,
                    "-u",
                    str(HERE),
                    "worker",
                    "--models",
                    arm,
                    "--tasks",
                    task,
                    "--seeds",
                    str(s),
                    "--workers",
                    str(a.workers),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print("Exit", run, rc, flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        codes = list(pool.map(launch, runs))
    report(cfg, w, runs)
    check(not any(codes), "Check failed train.log files")


if __name__ == "__main__":
    main()
