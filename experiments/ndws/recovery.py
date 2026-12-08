"""Read prior NDWS fusion runs without modifying their contents."""

import json
import math
import shutil
from pathlib import Path


def plan(old, arm, cfg, vit, data, smoke):
    import numpy as np
    import torch

    if not (old / "config.json").is_file():
        return "restart", 0
    prior = json.loads((old / "config.json").read_text())
    for k in ("seed", "batch", "epochs", "pretrain", "smoke", "check"):
        if prior[k] != cfg[k]:
            raise ValueError(f"Incompatible {k} in {old}")
    if (
        prior["arm"] != arm
        or Path(prior["data"]).resolve() != data
        or Path(prior["from_vit"]).resolve() != vit
    ):
        raise ValueError(f"Different arm, data or pretraining directory in {old}")
    if not (old / "stats.npy").is_file():
        return "restart", 0
    np.testing.assert_array_equal(
        np.load(old / "stats.npy"), np.load(vit / "stats.npy")
    )
    total = 1 if smoke else cfg["epochs"]
    rows = []
    if (old / "history.jsonl").exists():
        for line in (old / "history.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if row["stage"] != "forecast" or row["epoch"] != len(rows) + 1:
                raise ValueError(f"Unexpected training history in {old}")
            rows.append(row)
    if len(rows) == total and (old / "forecast.pt").is_file():
        try:
            best = max(rows, key=lambda r: r["val_ap"])
            selected = json.loads((old / "selection.json").read_text())
            valid = all(
                selected[k] == best[k] for k in ("stage", "epoch", "val_ap")
            ) and math.isfinite(selected["threshold"])
        except (FileNotFoundError, ValueError, KeyError):
            valid = False
        if valid:
            try:
                res = json.loads(
                    (old / ("smoke_val.json" if smoke else "test.json")).read_text()
                )
                for group in ("all", "new_active", "persistent"):
                    g = res[group]
                    if (
                        g["fixed"]["threshold"] != 0.5
                        or g["validation_cut"]["threshold"] != selected["threshold"]
                    ):
                        raise ValueError("Incomplete thresholds")
                    for mode in ("fixed", "validation_cut"):
                        if not all(
                            math.isfinite(g[mode][k])
                            for k in (
                                "f1",
                                "iou",
                                "tp",
                                "fp",
                                "fn",
                                "precision",
                                "recall",
                            )
                        ) or not all(
                            math.isfinite(g[k]) for k in ("ap", "pr_auc_trapezoid")
                        ):
                            raise ValueError("Incomplete scores")
                return "reuse", total
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                return "evaluate", total
    if (old / "last.pt").is_file():
        state = torch.load(old / "last.pt", map_location="cpu", weights_only=True)
        n = state["epoch"]
        if (
            state["arm"] != arm
            or state["seed"] != cfg["seed"]
            or not 1 <= n <= total
            or len(state["history"]) != n
        ):
            raise ValueError(f"Invalid resume checkpoint in {old}")
        return "resume", n
    return "restart", len(rows)


def copy_complete(src, dst, smoke):
    dst.mkdir(parents=True, exist_ok=False)
    for name in (
        "config.json",
        "stats.npy",
        "history.jsonl",
        "selection.json",
        "forecast.pt",
        "smoke_val.json" if smoke else "test.json",
    ):
        shutil.copy2(src / name, dst / name)


def save_epoch(root, net, opt, train, val, arm, seed, device, epoch):
    import torch

    state = dict(
        epoch=epoch,
        arm=arm,
        seed=seed,
        model=net.state_dict(),
        optimizer=opt.state_dict(),
        history=(root / "history.jsonl").read_text().splitlines(),
        selected=json.loads((root / "selection.json").read_text()),
        best=torch.load(root / "forecast.pt", map_location="cpu", weights_only=True),
        sampler=train.generator.get_state(),
        validation=val.generator.get_state(),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
    )
    tmp = root / "last.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(root / "last.pt")


def restore(old, root, net, opt, train, val, device):
    import torch

    state = torch.load(old / "last.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    train.generator.set_state(state["sampler"])
    val.generator.set_state(state["validation"])
    torch.set_rng_state(state["cpu"])
    if device == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    (root / "history.jsonl").write_text("\n".join(state["history"]) + "\n")
    (root / "selection.json").write_text(json.dumps(state["selected"], indent=2))
    torch.save(state["best"], root / "forecast.pt")
    shutil.copy2(old / "last.pt", root / "last.pt")
    return state["epoch"] + 1, state["selected"]
