"""Test saved Step 3 checkpoints at TS6 and optionally combine a Step 1 run."""

import argparse
from pathlib import Path
import step3
from step3 import g, torch, ARMS, smoke


def combine(ref, test, previous, df, out):
    old = g.pd.read_csv(previous / "comparison.csv")
    for arm in ("local", "mean", "cls"):
        f = g.validate(
            g.pd.read_csv(previous / (arm + ".csv"), dtype={"event": str}), test
        )
        for cohort, q in [("all", f), ("growth", f[f.tp + f.fn > 0])]:
            row = old[(old.arm == arm) & (old.cohort == cohort)]
            m = ref.r.summarize(q)
            m["pooled_iou"] = m["tp"] / (m["tp"] + m["fp"] + m["fn"])
            g.check(
                len(row) == 1
                and all(abs(row.iloc[0][k] - v) < 1e-7 for k, v in m.items()),
                f"Step 1 mismatch {arm} {cohort}",
            )
    g.check(len(old) == 6, "Unexpected Step 1 rows")
    both = g.pd.concat([old, df], ignore_index=True)
    g.atomic(both, out / "combined.csv")
    summary = (
        both[both.cohort == "all"]
        .set_index("arm")[["epoch", "macro_iou", "macro_f1", "pooled_iou"]]
        .copy()
    )
    growth = both[both.cohort == "growth"].set_index("arm")
    summary["growth_iou"] = growth.macro_iou
    summary["growth_f1"] = growth.macro_f1
    for k in summary.columns[1:]:
        summary[k] = summary[k] * 100
    print("Test metrics (%)", flush=True)
    print(summary.to_string(float_format=lambda v: f"{v:.3f}"))
    g.atomic(summary.reset_index(), out / "summary_pct.csv")
    print("Combined results", out / "summary_pct.csv")


def main():
    import tempfile

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--step1", type=Path, help="Optional Step 1 eval directory")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    g.configure(6)
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    root = g.ROOT / "firevibe-ts6-step3-val-v1" / "4211"
    ref.r.SEED = 4211
    spec = g.GRID["boundary_b3"]
    ck = g.vit_dir() / "best.pt"
    g.check(g.read(ck.parent / "selection.json")["sha256"] == g.sha(ck), "Wrong ViT")
    state = ref.r.load(ck)["model"]
    data = g.datasets(ref, w, g.CACHE, spec, "no_d", None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for arm in ARMS:
        p = root / arm
        settings = g.read(p / "settings.json")
        expected = dict(
            cfg,
            program=g.sha(Path(step3.__file__)),
            shared=g.sha(Path(step3.__file__).with_name("step2.py")),
            driver=g.sha(Path(g.__file__)),
            arm=arm,
            ts=6,
            threshold=0.5,
            vit=g.sha(ck),
            windows=g.sha(g.SRC[6] / "spread_windows.csv"),
        )
        g.check(
            all(settings[k] == v for k, v in expected.items()), f"Wrong settings {arm}"
        )
        b = ref.r.load(p / "best.pt")
        g.check(
            (b["ts"], b["stage"], b["temporal"], b["threshold"])
            == (6, "spread", "mean", 0.5),
            "Wrong checkpoint",
        )
        g.check(b["mode"] == arm, "Wrong Step 3 arm")
        net = step3.build(ref, state, arm)
        net.load_state_dict(b["model"], strict=True)
        models[arm] = (net.eval(), b["epoch"], g.sha(p / "best.pt"))
        print(arm, "loaded epoch", b["epoch"], device, flush=True)
    test = w[w.role == "test_ba"]
    g.check(
        (
            test.event.nunique(),
            len(test),
            int(test.nan_zero_positives.sum()),
            int((test.nan_zero_positives > 0).sum()),
        )
        == (24, 710, 43926, 534),
        "Unexpected test set",
    )
    with g.parallel_io(ref, data, device, args.workers, 1), torch.no_grad():

        def evaluate(net, index, windows):
            raw = ref.r.evaluate(net.to(device), data[index], device, "spread", 0.5)
            return g.validate(raw.rename(columns={"date": "target_date"}), windows)

        for arm, (net, epoch, h) in models.items():
            f = evaluate(net, 1, w[w.role == "val"])
            old = g.pd.read_csv(root / arm / "comparison.csv").set_index("cohort")
            for cohort, q in [("all", f), ("growth", f[f.tp + f.fn > 0])]:
                m = ref.r.summarize(q)
                g.check(
                    epoch == old.loc[cohort, "epoch"]
                    and all(
                        abs(m[k] - old.loc[cohort, k]) < 1e-4
                        for k in ("macro_iou", "macro_f1")
                    ),
                    f"Validation mismatch {arm} {cohort}: {m}",
                )
            print("PASS val", arm, ref.r.summarize(f), flush=True)
        if not args.test:
            return
        base = g.ROOT / "firevibe-ts6-step3-test-v1" / "4211"
        base.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=base, prefix="eval-"))
        print("Output", out, flush=True)
        rows = []
        for arm, (net, epoch, h) in models.items():
            print("Testing", arm, flush=True)
            f = evaluate(net, 2, test)
            g.atomic(f, out / (arm + ".csv"))
            for cohort, q in [("all", f), ("growth", f[f.tp + f.fn > 0])]:
                m = ref.r.summarize(q)
                rows.append(
                    dict(
                        arm=arm,
                        cohort=cohort,
                        epoch=epoch,
                        **m,
                        pooled_iou=m["tp"] / (m["tp"] + m["fp"] + m["fn"]),
                        sha256=h,
                    )
                )
            print("Finished", arm, flush=True)
        df = g.pd.DataFrame(rows)
        g.atomic(df, out / "comparison.csv")
        print(df.drop(columns="sha256").to_string(index=False))
        print("Results", out / "comparison.csv")
        if args.step1:
            combine(ref, test, args.step1, df, out)


if __name__ == "__main__":
    main()
