"""Run the four NDWS arms concurrently on the same allocated GPU."""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ARMS = ("unet", "gate", "vit", "both")


def summarize(root, seed, smoke, arms=ARMS, references=None):
    rows = []
    for arm in arms:
        path = (
            (references or {}).get(arm, root)
            / ("smoke" if smoke else "train")
            / f"{arm}-{seed}"
        )
        choice = json.loads((path / "selection.json").read_text())
        results = json.loads(
            (path / ("smoke_val.json" if smoke else "test.json")).read_text()
        )
        for group, scores in results.items():
            for mode in ("fixed", "validation_cut"):
                rows.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        split="smoke_val" if smoke else "test",
                        group=group,
                        mode=mode,
                        epoch=choice["epoch"],
                        val_ap=choice["val_ap"],
                        ap=scores["ap"],
                        pr_auc_trapezoid=scores["pr_auc_trapezoid"],
                        **scores[mode],
                    )
                )
    dest = root / ("smoke_val.csv" if smoke else "comparison.csv")
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Results", dest, flush=True)


def launch(common, arms, root, check):
    active = {}
    failures = []

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        for arm in arms:
            log = None if check else (root / f"{arm}.log").open("x")
            try:
                proc = subprocess.Popen(
                    common + ["--arm", arm],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                active[arm] = proc
                print("Starting", arm, proc.pid, log.name if log else "", flush=True)
            finally:
                if log:
                    log.close()
        while active:
            for arm, proc in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del active[arm]
                if rc:
                    failures.append(arm)
                print("Finished" if not rc else "FAILED", arm, "exit", rc, flush=True)
            if active:
                time.sleep(1)
    finally:
        for proc in active.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc in active.values():
            proc.wait()
    if failures:
        raise SystemExit("Failed arms: " + ", ".join(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New run directory")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=4211)
    p.add_argument("--pretrain", type=int, default=10)
    p.add_argument("--epochs", type=int, default=20)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Parallel forward and backward only, no output files",
    )
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="64 training and 16 validation tiles, CPU allowed",
    )
    a = p.parse_args()
    if a.workers < 0 or a.batch < 1 or a.epochs < 1 or a.pretrain < 0:
        p.error("Invalid workers, batch or epoch count")
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    import torch

    from ndws import read, records

    data = a.data.expanduser().resolve()
    root = a.out.expanduser().resolve()
    for split in ("train", "eval", "test"):
        examples = records(data, split)
        read(examples[0])
        print(split, len(examples), flush=True)
    if not a.smoke and not torch.cuda.is_available():
        p.error(
            "CUDA unavailable. Use a GPU allocation or --smoke for a CPU check."
        )
    print(
        "Device",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        flush=True,
    )
    if root.exists():
        p.error(f"Choose a new --out directory. Existing run protected: {root}")
    if not a.check:
        root.mkdir(parents=True, exist_ok=False)
    common = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("train.py").resolve()),
        "--data",
        str(data),
        "--out",
        str(root),
        "--batch",
        str(a.batch),
        "--workers",
        str(a.workers),
        "--seed",
        str(a.seed),
        "--epochs",
        str(a.epochs),
        "--pretrain",
        str(a.pretrain),
    ]
    if a.check:
        common.append("--check")
    if a.smoke:
        common.append("--smoke")
    launch(common, ARMS, root, a.check)
    if not a.check:
        summarize(root, a.seed, a.smoke)
    print(
        "PASS 4/4",
        "check" if a.check else "smoke" if a.smoke else "training",
        flush=True,
    )


if __name__ == "__main__":
    main()
