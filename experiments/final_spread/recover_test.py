"""Score saved, validation-selected TS4 models. Never trains or changes an existing snapshot."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def detection_coverage(d, cache, ts):
    """Independently reconstruct valid pixels from the raw test protocol."""
    tables, audit = {}, []
    for role, task, n, n_events in [
        ("test_af", "AF", 85, 17),
        ("test_ba", "BA", 699, 24),
    ]:
        candidates = d.detection_rows(role, ts)
        if (len(candidates), candidates.event.nunique()) != (
            n,
            n_events,
        ) or candidates.duplicated(["event", "last_input"]).any():
            raise ValueError(f"Unexpected candidate keys for {task}")
        keep = []
        for q in candidates.itertuples():
            i = q.target_index - 1
            f = cache / q.event / f"{i:03d}.npz"
            with np.load(f) as meta:
                if str(meta["date"]) != q.last_input:
                    raise ValueError(f"Date mismatch in {f}")
                known = np.unpackbits(
                    meta["labels"][2 if task == "AF" else 3], axis=-1
                ).astype(bool)
            if task == "BA" and d.roles.at[q.event, "label_sel"] == 0:
                per = d.day(q.event, i)[7]
                expected = np.isfinite(per) & (per != -1)
            else:
                expected = np.ones((d.N, d.N), bool)
            if not np.array_equal(known, expected):
                raise ValueError(f"Cached label mask differs from raw data in {f}")
            count = int(known.sum())
            keep.append(count > 0)
            audit.append(
                dict(
                    task=task,
                    event=q.event,
                    date=q.last_input,
                    valid_pixels=count,
                    status="scored" if count else "no_valid_reference",
                )
            )
        tables[task] = candidates.loc[keep].copy()
        if tables[task].empty:
            raise ValueError(f"No usable labels for {task}")
        print(
            task,
            "candidates",
            n,
            "scored",
            sum(keep),
            "events",
            tables[task].event.nunique(),
            "excluded",
            n - sum(keep),
            flush=True,
        )
    return tables, pd.DataFrame(audit)


def check_keys(scores, test, tables):
    if set(scores.task) != {"spread", "AF", "BA"}:
        raise ValueError("Unexpected task list")
    for name, frame in {"spread": test, **tables}.items():
        col = "target_date" if name == "spread" else "last_input"
        expected = pd.MultiIndex.from_frame(
            frame[["event", col]].rename(columns={col: "date"})
        )
        actual = scores[scores.task == name].set_index(
            ["event", "date"], verify_integrity=True
        )
        if not expected.is_unique or not actual.index.sort_values().equals(
            expected.sort_values()
        ):
            raise ValueError(
                f"{name} coverage mismatch. Missing {list(expected.difference(actual.index))[:5]}, extra {list(actual.index.difference(expected))[:5]}"
            )
        if name == "spread" and not np.array_equal(
            (actual.tp + actual.fn).reindex(expected).to_numpy(),
            frame.nan_zero_positives.to_numpy(),
        ):
            raise ValueError("Spread positives differ from manifest")


def read_config(out, clean, assets):
    cfg = json.loads((out / "config.json").read_text())
    direction = cfg.get("experiment") == "directions"
    if direction:
        if cfg["tiny"] or cfg["ts"] != 4:
            raise ValueError("Expected full TS4 direction run")
        paths = dict(raw=cfg["raw"], clean=clean, assets=assets)
        cache = Path(cfg["cache"])
        hashes = {**cfg["assets"], **cfg["code"]}
    else:
        if cfg["lengths"] != [4] or cfg["modes"] != ["sum", "spatial_gate"]:
            raise ValueError("Expected TS4 fusion run")
        paths = cfg["paths"]
        cache = out / "cache"
        hashes = cfg["hashes"]
    raw, clean, assets = [Path(paths[k]) for k in ("raw", "clean", "assets")]
    files = [
        clean / "split.csv",
        assets / "boundary_gpu/assets/windows.csv.gz",
        assets / "boundary_gpu/assets/firms.csv.gz",
        assets / "spacetime_vit/assets/af_thresholds.json",
        assets / "spacetime_vit_night/official_af_hashes.csv",
        *sorted((out / "code").glob("*.py")),
    ]
    if {p.name: digest(p) for p in files} != hashes:
        raise ValueError("Snapshot or protocol assets changed")
    if not (cache / "complete").is_file():
        raise ValueError("Incomplete daily cache")
    return cfg, direction, cache, (raw, clean, assets)


def score(r, out, cfg, direction, cache, w, tables, choices, device, dest):
    test = w[(w.ts == 4) & (w.role == "test_ba")]
    if len(test) != 730 or test.event.nunique() != 24:
        raise ValueError("Expected 730 spread windows across 24 fires")
    common = pd.MultiIndex.from_frame(
        w[(w.ts == 6) & (w.role == "test_ba")][["event", "target_date"]].rename(
            columns={"target_date": "date"}
        )
    )
    folder = out / "ts4"
    arms = r.ARMS if direction else r.FUSION_MODES
    if [c["mode"] for c in choices] != list(arms):
        raise ValueError("Missing selected model")
    frames = []
    for c in choices:
        m = c["mode"]
        print(
            "Test only", m, "epoch", c["epoch"], "threshold", c["threshold"], flush=True
        )
        ck = r.load(folder / m / "best.pt")
        if (
            ck["stage"] != "spread"
            or ck["ts"] != 4
            or ck["temporal"] != cfg["temporal"]
            or any(
                ck[k] != c[k] for k in ("ts", "mode", "epoch", "threshold", "macro_iou")
            )
        ):
            raise ValueError(f"Checkpoint mismatch for {m}")
        if direction:
            model = r.SpreadUNet(r.FireViT(4), m)
            ds = r.data(test, cache, folder, m, 4)
        else:
            model = r.SpreadUNet(r.FireViT(4), temporal_mode=cfg["temporal"], fusion=m)
            ds = r.d.Samples(test, cache, np.load(folder / "stats.npy"), 4)
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        pieces = [r.evaluate(model, ds, device, "spread", c["threshold"])]
        for task, rows in tables.items():
            det = r.d.Samples(rows, cache, ds.stats, 4, False)
            pieces.append(r.evaluate(model.vit, det, device, task))
        scores = pd.concat(pieces, ignore_index=True).assign(ts=4, mode=m)
        check_keys(scores, test, tables)
        scores.to_csv(dest / f"{m}_test_frames.csv", index=False)
        frames.append(scores)
        del model
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows.to_csv(dest / "test_frames.csv", index=False)
    r.report(all_rows, common, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--clean", type=Path)
    ap.add_argument("--assets", type=Path)
    ap.add_argument(
        "--audit",
        action="store_true",
        help="Check raw labels and cached masks without inference",
    )
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the original run to release its lock",
    )
    a = ap.parse_args()
    out = a.run.resolve(strict=True)
    root = out.parent.parent
    clean = a.clean or root / "spacetime_vit_runs/ts4-clean-Knkivi"
    assets = a.assets or Path(__file__).resolve().parent.parent
    with (out / "run.lock").open("r+b") as lock:
        if a.wait:
            print("Waiting for exclusive access", out, flush=True)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if a.wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise SystemExit("Run is active. Retry after it exits or pass --wait.")
        cfg, direction, cache, paths = read_config(out, clean, assets)
        sys.path.insert(0, str(out / "code"))
        import run as r

        r.torch.set_num_threads(2)
        r.torch.backends.mha.set_fastpath_enabled(False)
        w = r.d.setup(*paths)
        if not a.audit and (out / "comparison.csv").exists():
            print("Original comparison exists", out / "comparison.csv")
            return
        target = out / "recovered_test"
        if not a.audit and target.exists():
            if not (target / "comparison.csv").is_file():
                raise ValueError("Incomplete recovery output")
            print(pd.read_csv(target / "comparison.csv").to_string(index=False))
            print("Already recovered", target)
            return
        if not a.audit:
            if not (out / "selection.json").is_file():
                raise SystemExit("No frozen selection.json. Finish validation first.")
            choices = json.loads((out / "selection.json").read_text())["validation"]
            if not a.cpu and not r.torch.cuda.is_available():
                raise SystemExit("Run on an allocated GPU or pass --cpu.")
        tables, audit = detection_coverage(r.d, cache, 4)
        if a.audit:
            return
        with tempfile.TemporaryDirectory(prefix=".test-", dir=out) as td:
            dest = Path(td) / "results"
            dest.mkdir()
            audit.to_csv(dest / "detection_coverage.csv", index=False)
            score(
                r,
                out,
                cfg,
                direction,
                cache,
                w,
                tables,
                choices,
                "cpu" if a.cpu else "cuda",
                dest,
            )
            (dest / "provenance.json").write_text(
                json.dumps(
                    dict(
                        selection_sha256=digest(out / "selection.json"),
                        recovery_sha256=digest(Path(__file__)),
                        config_sha256=digest(out / "config.json"),
                    ),
                    indent=2,
                )
            )
            dest.rename(target)
        print("Recovered test results", target, flush=True)


if __name__ == "__main__":
    main()
