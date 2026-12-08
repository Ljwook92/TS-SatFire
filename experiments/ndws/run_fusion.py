"""Compare five gate-free NDWS models, training only the three missing controls."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from run_four import launch, summarize

NEW = ("vit_only", "latent_only", "prob_only")
ORDER = ("unet", *NEW, "vit")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "reference", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=4211)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--recover-from",
        type=Path,
        help="Read an interrupted fusion run into a fresh --out",
    )
    a = p.parse_args()
    if a.workers < 0:
        p.error("--workers must be nonnegative")
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    import torch
    import numpy as np
    from ndws import records, read

    data, ref, out = (v.expanduser().resolve() for v in (a.data, a.reference, a.out))
    if out.exists():
        p.error(f"Use a new output directory. Protected: {out}")
    for split in ("train", "eval", "test"):
        ids = records(data, split)
        read(ids[0])
        print(split, len(ids), flush=True)
    stage = "smoke" if a.smoke else "train"
    paths = {arm: ref / stage / f"{arm}-{a.seed}" for arm in ("unet", "vit")}
    for arm, path in paths.items():
        cfg = json.loads((path / "config.json").read_text())
        expected = dict(arm=arm, seed=a.seed, smoke=a.smoke, check=False)
        if not a.smoke:
            expected.update(batch=16, epochs=20)
            if arm == "vit":
                expected["pretrain"] = 10
        for k, v in expected.items():
            if cfg[k] != v:
                p.error(f"{path}: {k} expected {v}, got {cfg[k]}")
        if Path(cfg["data"]).resolve() != data:
            p.error(f"Data path differs from {path}/config.json")
        history = [
            json.loads(line)
            for line in (path / "history.jsonl").read_text().splitlines()
        ]
        for tag, n in (
            ("forecast", cfg["epochs"]),
            ("pretrain", cfg["pretrain"] if arm == "vit" else 0),
        ):
            rows = [r for r in history if r["stage"] == tag]
            if [r["epoch"] for r in rows] != list(
                range(1, (min(n, 1) if a.smoke else n) + 1)
            ):
                p.error(f"Incomplete {tag} for {arm}")
            if tag == "forecast":
                selected = json.loads((path / "selection.json").read_text())
                if selected["epoch"] != max(rows, key=lambda r: r["val_ap"])["epoch"]:
                    p.error(f"Unexpected model selection for {arm}")
        res = json.loads(
            (path / ("smoke_val.json" if a.smoke else "test.json")).read_text()
        )
        for group in ("all", "new_active", "persistent"):
            if res[group]["fixed"]["threshold"] != 0.5:
                p.error(f"Unexpected threshold for {arm}")
        print("Reuse", arm, path, flush=True)
    vit = paths["vit"]
    np.testing.assert_array_equal(
        np.load(vit / "stats.npy"), np.load(paths["unet"] / "stats.npy")
    )
    if not (vit / "pretrain.pt").is_file():
        p.error(f"Missing {vit}/pretrain.pt")
    from recovery import plan, copy_complete

    pending = list(NEW)
    old_root = None
    if a.recover_from:
        old_root = a.recover_from.expanduser().resolve()
        if not old_root.is_dir() or old_root == ref or old_root in out.parents:
            p.error("Supply the previous fusion folder and a separate fresh --out")
        for arm in NEW:
            old = old_root / stage / f"{arm}-{a.seed}"
            action, n = plan(old, arm, cfg, vit, data, a.smoke)
            print(arm, action, "saved epochs", n, flush=True)
            if action == "reuse":
                pending.remove(arm)
    if pending and not a.smoke and not a.check and not torch.cuda.is_available():
        p.error("Full training requires an allocated GPU")
    print(
        "Device",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        flush=True,
    )
    common = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("train.py").resolve()),
        "--data",
        str(data),
        "--out",
        str(out),
        "--from-vit",
        str(vit),
        "--seed",
        str(a.seed),
        "--workers",
        str(a.workers),
        "--batch",
        str(cfg["batch"]),
        "--epochs",
        str(cfg["epochs"]),
        "--pretrain",
        str(cfg["pretrain"]),
    ]
    if a.check:
        common.append("--check")
    else:
        out.mkdir(parents=True, exist_ok=False)
    if a.smoke:
        common.append("--smoke")
    if old_root:
        common.extend(["--recover-from", str(old_root)])
        if not a.check:
            for arm in set(NEW) - set(pending):
                rel = Path(stage) / f"{arm}-{a.seed}"
                copy_complete(old_root / rel, out / rel, a.smoke)
    if pending:
        launch(common, pending, out, a.check)
    if not a.check:
        summarize(out, a.seed, a.smoke, ORDER, dict.fromkeys(paths, ref))
        with (out / ("smoke_val.csv" if a.smoke else "comparison.csv")).open() as f:
            rows = list(csv.DictReader(f))
        print("Fixed 0.5 | percentages | vit = U-Net + both fusion paths")
        for group in ("all", "new_active", "persistent"):
            subset = [r for r in rows if r["group"] == group and r["mode"] == "fixed"]
            if (
                len(subset) != 5
                or len({int(r["tp"]) + int(r["fn"]) for r in subset}) != 1
            ):
                raise ValueError("Mismatched target counts or missing results")
            print(group, "          F1      IoU       AP")
            for r in subset:
                print(
                    f"{r['arm']:14}",
                    *(f"{100*float(r[k]):7.3f}" for k in ("f1", "iou", "ap")),
                )
    print("PASS 3/3", "check" if a.check else "smoke" if a.smoke else "training")


if __name__ == "__main__":
    main()
