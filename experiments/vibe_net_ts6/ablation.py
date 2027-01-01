"""Table IV. Five seeds, all pixels eligible for spread, no ViT pretraining."""

import argparse, fcntl, gc, hashlib, json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import train as base
from train import g, torch, np, pd, check, SEEDS, METRICS, ROLES
import unet

HERE = Path(__file__).resolve()
FINAL = g.ROOT / "vibe-net-ts6-env-nan0-fullpixel-v1"
OUT = g.ROOT / "vibe-net-ts246-env-nan0-fullpixel-ablation-v1"
ARMS = {"boundary_b3": "ViBE-Net", "no_gates": "U-Net + ViT", "unet": "U-Net"}
LENGTHS = (2, 4, 6)
AUDIT = {
    2: "7dccdd3a6a07eec39292ac2b938464af48f55a31e32f0e9ecda248214debeac7",
    4: "76c601e181d020f4cccd3bd18a3edbcbf91ca734f71580d5b2a6be18bfaee0bb",
    6: "8bb4c93d9a5b58f2f527973e95a58f8ecb521087dbe4c80d536a9e1656783709",
}


def archived(t, m):
    return t == 6 and m == "boundary_b3"


def folder(t, s, m):
    if archived(t, m):
        return FINAL / str(s) / "ts6/spread"
    return OUT / f"ts{t}" / str(s) / m


def setup(t):
    g.configure(t)
    ref, cfg = g.preflight()
    w = g.load_windows(t, ref.d.dates)
    test = w[w.role.eq("test_ba")]
    targets = sorted(
        (q.event, q.target_date, int(q.label_sel), int(q.nan_zero_positives))
        for q in test.itertuples()
    )
    check(
        test.event.nunique() == 24
        and hashlib.sha256(json.dumps(targets).encode()).hexdigest() == AUDIT[t],
        f"TS{t} target mismatch",
    )
    check(g.read(FINAL / "inputs.json")["base"] == cfg, "Original cache/code mismatch")
    check(
        g.sha(FINAL / "stats.npy") == g.read(FINAL / "stats.json")["sha256"],
        "Final statistics changed",
    )
    return ref, cfg, w


def checkpoint(cfg, t, s):
    if t == 6:
        p = base.vit_path(cfg, s).parent
    elif s == 4211:
        p = g.vit_dir()
    else:
        p = g.ROOT / "vibe-net-ts24-seeds-v1" / str(s) / f"ts{t}" / "vit8"
    path = p / "best.pt"
    meta = g.read(p / "settings.json")
    check(
        meta == g.pre_config(dict(cfg, seed=s, launcher=meta["launcher"])),
        f"Wrong TS/seed/settings {p}",
    )
    sel = g.read(p / "selection.json")
    h = g.frame(p / "history.csv")
    digest = g.sha(path)
    check(
        digest == sel["sha256"]
        and h.epoch.tolist() == list(range(1, g.PRE_EPOCHS + 1))
        and int(h.loc[h.macro_iou.idxmax(), "epoch"]) == sel["epoch"]
        and np.isclose(h.macro_iou.max(), sel["macro_iou"]),
        f"Invalid ViT selection {p}",
    )
    if t == 6:
        check(
            g.read(folder(t, s, "boundary_b3") / "settings.json")["vit_sha256"]
            == digest,
            "ViT differs from final TS6",
        )
    elif s != 4211:
        old = p.parent / "boundary_b3/settings.json"
        if old.exists():
            check(g.read(old)["vit"] == digest, f"ViT changed: {old}")
    return dict(vit_path=str(path), vit_sha256=digest, vit_epoch=sel["epoch"])


def settings(cfg, t, s, m):
    return dict(
        ts=t,
        seed=s,
        arm=m,
        base=cfg,
        eligible_mask=False,
        env_stats=g.sha(FINAL / "stats.npy"),
        threshold=0.5,
        spread_epochs=base.EPOCHS,
        windows=g.sha(g.SRC[t] / "spread_windows.csv"),
        scripts=[
            g.sha(Path(f)) for f in (HERE, base.__file__, g.__file__, unet.__file__)
        ],
        **({} if m == "unet" else checkpoint(cfg, t, s)),
    )


def datasets(w, m):
    stats = np.load(FINAL / "stats.npy")
    spec = g.GRID["no_gates" if m == "unet" else m]
    return tuple(
        base.FullPixel(w[w.role.eq(r)], g.CACHE, stats, spec, "no_d", None)
        for r in ROLES
    )


def model(ref, c):
    ck = ref.r.load(Path(c["vit_path"]))
    check(ck["epoch"] == c["vit_epoch"], "Wrong ViT epoch")
    return g.build(ref, g.GRID[c["arm"]], ck["model"], "no_d")


def run(ref, cfg, w, t, s, m, workers, device="cuda"):
    check(not archived(t, m), "TS6 ViBE-Net is read-only")
    p = folder(t, s, m)
    p.mkdir(parents=True, exist_ok=True)
    with (p / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c = settings(cfg, t, s, m)
        ref.data.freeze(p / "settings.json", c)
        test = w[w.role.eq("test_ba")]
        if not (p / "test.csv").exists():
            ref.r.SEED = s
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            sets = datasets(w, m)
            base.check_mask(ref, sets)
            print("Training", t, s, m, "ViT epoch", c.get("vit_epoch"), flush=True)
            if m == "unet":
                unet.train_unet(ref, sets, w, p, workers, base.EPOCHS, device)
            else:
                net = model(ref, c)
                with g.parallel_io(ref, sets, device, workers, 1):
                    best = ref.r.fit(
                        net, sets[0], sets[1], device, "spread", p, base.EPOCHS
                    )
                    check(best["threshold"] == 0.5, "Threshold changed")
                    ref.data.freeze(p / "selection.json", best)
                    result = ref.r.evaluate(net, sets[2], device, "spread", 0.5).rename(
                        columns={"date": "target_date"}
                    )
                g.atomic(g.validate(result, test), p / "test.csv")
        print("Complete", t, s, m, base.score(p, test), flush=True)


def paired(df):
    """Paired changes in percentage points, positive when masking improves scores."""
    rows = []
    for t in LENGTHS:
        _, cfg, w = setup(t)
        test = w[w.role.eq("test_ba")]
        for m, name in ARMS.items():
            for seed in SEEDS:
                old = Path(
                    str(folder(t, seed, m)).replace(
                        "env-nan0-fullpixel-", "env-nan0-masked-"
                    )
                )
                if not (old / "test.csv").exists():
                    print("Skipping optional paired comparison, missing", old)
                    return
                prior = g.read(old / "settings.json")
                current = g.read(folder(t, seed, m) / "settings.json")
                keys = [
                    "base",
                    "seed",
                    "windows",
                    "env_stats",
                    "threshold",
                    "spread_epochs",
                ]
                if m != "unet":
                    keys += ["vit_sha256", "vit_epoch"]
                if not archived(t, m):
                    keys += ["ts", "arm"]
                check(
                    prior["eligible_mask"] is True
                    and all(prior[k] == current[k] for k in keys),
                    f"Unmatched masked experiment {old}",
                )
                rows.append(dict(ts=t, model=name, seed=seed, **base.score(old, test)))
    keys = ["ts", "model", "seed"]
    mask = pd.DataFrame(rows).set_index(keys, verify_integrity=True)
    raw = df.set_index(keys, verify_integrity=True)
    cols = METRICS + base.COUNTS
    diff = (mask[cols] - raw[cols]).reset_index()
    check(len(diff) == 45 and diff.notna().all().all(), "Incomplete seed pairs")
    g.atomic(diff, OUT / "masked_minus_fullpixel.csv")
    means = diff.groupby(["ts", "model"])[cols].mean()
    g.atomic(means.reset_index(), OUT / "masked_minus_fullpixel_mean.csv")
    print(
        "Masked minus full pixel (pp and counts)", means.round(4).to_string(), sep="\n"
    )


def report():
    rows = []
    OUT.mkdir(exist_ok=True)
    for t in LENGTHS:
        _, cfg, w = setup(t)
        test = w[w.role.eq("test_ba")]
        for m, name in ARMS.items():
            pending = []
            for s in SEEDS:
                p = folder(t, s, m)
                if not (p / "test.csv").exists():
                    check(not archived(t, m), f"Missing archived {p}")
                    pending.append(s)
                    continue
                c = g.read(p / "settings.json")
                if archived(t, m):
                    check(
                        c["seed"] == s
                        and c["eligible_mask"] is False
                        and c["threshold"] == 0.5
                        and c["spread_epochs"] == base.EPOCHS
                        and c["env_stats"] == g.sha(FINAL / "stats.npy")
                        and c["windows"] == g.sha(g.SRC[t] / "spread_windows.csv")
                        and c["base"] == cfg
                        and c["script"] == g.sha(base.HERE)
                        and c["model_source"] == g.sha(Path(g.__file__)),
                        f"Wrong TS6 settings {p}",
                    )
                else:
                    check(c == settings(cfg, t, s, m), f"Changed settings {p}")
                rows.append(dict(ts=t, model=name, seed=s, **base.score(p, test)))
            print(f"TS{t} {name:12} {5-len(pending)}/5", pending or "OK")
    df = pd.DataFrame(rows)
    g.atomic(df, OUT / "per_seed.csv")
    print(f"Complete {len(rows)}/45 (5 archived)")
    if len(rows) == 45:
        tab = df.groupby(["model", "ts"])[METRICS].agg(["mean", "std"])
        print(tab.round(4).to_string())
        tab.columns = ["_".join(x) for x in tab.columns]
        g.atomic(tab.reset_index(), OUT / "summary.csv")
        table = pd.DataFrame(
            [
                dict(
                    model=name,
                    **{
                        k: " / ".join(
                            f"{tab.loc[(name,t),k+'_mean']:.2f}" for t in LENGTHS
                        )
                        for k in METRICS
                    },
                )
                for name in reversed(list(ARMS.values()))
            ]
        )
        g.atomic(table, OUT / "table_iv.csv")
        paired(df)
        print("TS 2 / 4 / 6 (%)", table.to_string(index=False), OUT, sep="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "all", "worker", "report"])
    ap.add_argument("--ts", type=int, nargs="+", choices=LENGTHS, default=list(LENGTHS))
    ap.add_argument("--jobs", type=int, choices=range(1, 6), default=5)
    ap.add_argument("--workers", type=int, choices=range(5), default=1)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    a = ap.parse_args()
    if a.action == "report":
        return report()
    check(torch.cuda.is_available(), "CUDA unavailable")
    if a.action == "worker":
        check(len(a.ts) == 1 and a.seed in SEEDS, "Worker requires one TS and seed")
        t = a.ts[0]
        ref, cfg, w = setup(t)
        for m in ARMS:
            if not archived(t, m):
                run(ref, cfg, w, t, a.seed, m, a.workers)
                gc.collect()
                torch.cuda.empty_cache()
        return
    check(
        len(set(a.ts)) == len(a.ts) and a.seed is None, "Duplicate TS or invalid seed"
    )
    print(torch.cuda.get_device_name(0), flush=True)
    OUT.mkdir(exist_ok=True)
    for t in a.ts:
        ref, cfg, w = setup(t)
        for s in SEEDS:
            c = settings(cfg, t, s, "no_gates")
            model(ref, c)
            print("PASS ViT", t, s, c["vit_epoch"], flush=True)
        base.check_mask(ref, datasets(w, "boundary_b3"))
        print("PASS TS", t, g.COUNTS[t], flush=True)
    report()
    if a.action == "check":
        return

    def launch(s):
        for t in a.ts:
            if all((folder(t, s, m) / "test.csv").exists() for m in ARMS):
                continue
            log = OUT / f"ts{t}-{s}.log"
            with log.open("a") as f:
                print("Starting", log, flush=True)
                rc = subprocess.call(
                    [
                        sys.executable,
                        "-u",
                        str(HERE),
                        "worker",
                        "--ts",
                        str(t),
                        "--seed",
                        str(s),
                        "--workers",
                        str(a.workers),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            print("Exit", t, s, rc, flush=True)
            if rc:
                return rc
        return 0

    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(a.jobs) as pool:
            codes = list(pool.map(launch, SEEDS))
        report()
        check(not any(codes), f"Inspect logs {OUT} {codes}")


if __name__ == "__main__":
    main()
