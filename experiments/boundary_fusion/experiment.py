"""Interactive TS4 A-D comparisons using two frozen, incident-cross-fitted ViTs."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.extend(
    str(HERE.parent / p)
    for p in ("spacetime_vit_night", "spacetime_vit", "boundary_gpu")
)
from clean_ts4 import dataset
from night_model import NightViT
from run import objective, save
from train import boundary_loss
from spread_afba import Forecasts, fold_assignment
from matched_area_ts4 import counts
from ts4_residual_kriging import (
    load_windows,
    archived_probability,
    fixed_area_mask,
    select_area,
    support,
    krige,
    BLOCK,
    FIXED,
)
from retrain_negative_six import VIT_KEEP, DROP_CNN
from official_feature_importance import CNN
from decoder import BoundaryFusionDecoder
from advance import samples, fields, fit_variogram

HISTORY = ("distance_km", "recent_distance_km", "new_record", "has_edge")
ARMS = [(a, k) for a in "ABCD" for k in (0, 1)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_array(path, **data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


@lru_cache(maxsize=12)
def grid(folder):
    return np.load(folder / "xy.npy")


@lru_cache(maxsize=10)
def footprint(folder, index):
    with np.load(folder / f"{index:03d}.npz") as f:
        return str(f["date"]), np.unpackbits(f["past"]).reshape(256, 256).astype(bool)


def pair(folder, index):
    d0, a = footprint(folder, index - 1)
    d1, b = footprint(folder, index)
    if (pd.Timestamp(d1) - pd.Timestamp(d0)).days != 1:
        raise ValueError(f"Daily history gap {folder} {d1}")
    return a, b, grid(folder)


def transitions(rows):
    return sorted(
        {
            (r.event, j)
            for r in rows.itertuples()
            for j in range(r.target_index - 3, r.target_index)
        }
    )


def prepare_history(rows, cache, out, params):
    for event, j in transitions(rows):
        path = out / "history" / event / f"{j}.npz"
        if not path.exists():
            write_array(path, x=fields(*pair(cache / event, j), params).astype("f2"))


@torch.inference_mode()
def prepare_vit(rows, roles, cfg, fold, out, device):
    root, clean, reduced = cfg
    data = dataset(clean / "cache", roles)
    folder = root / f"fold_{fold}"
    with np.load(folder / "norm.npz") as f:
        data.mu, data.sd = f["mu"], f["sd"]
    vit = NightViT(ts=4, keep_channels=VIT_KEEP if reduced else None).to(device).eval()
    vit.load_state_dict(
        torch.load(folder / "last.pt", map_location="cpu", weights_only=True)["model"]
    )
    required = {(r.event, r.last_input) for r in rows.itertuples()}
    seen = set()
    features = []
    # Last attention block output precedes upsampling, in B,T,H,W,C order.
    handle = vit.blocks[-1].register_forward_hook(
        lambda module, args, y: features.append(
            y[:, -1].permute(0, 3, 1, 2).contiguous()
        )
    )
    try:
        for i, (event, _, window) in enumerate(data.windows):
            key = event, window[-1].date
            if key not in required:
                continue
            seen.add(key)
            path = out / f"features_{fold}" / event / (key[1] + ".npz")
            if path.exists():
                continue
            x = data[i][0].to(device)
            features.clear()
            maps = torch.stack([vit(x[j : j + 1], j)[0, -1].sigmoid() for j in (0, 1)])
            latent = torch.cat(features, dim=1)[0]
            if (
                latent.shape != (64, 64, 64)
                or not torch.isfinite(latent).all()
                or not torch.isfinite(maps).all()
            ):
                raise ValueError(f"Invalid ViT output at {key}")
            write_array(
                path, maps=maps.cpu().numpy(), latent=latent.cpu().numpy().astype("f2")
            )
    finally:
        handle.remove()
    if seen != required:
        raise ValueError(f"Missing ViT inputs: {required-seen}")


class Inputs:
    def __init__(self, rows, cache, out, reduced, device):
        self.base = Forecasts(rows, cache, None, False)
        self.out, self.cache, self.device = out, cache, device
        self.h = [
            21 * t + i for t in range(4) for i, n in enumerate(CNN[:21]) if n in HISTORY
        ]
        self.e = [
            21 * t + i
            for t in range(4)
            for i, n in enumerate(CNN[:21])
            if n not in HISTORY and not (reduced and n in DROP_CNN)
        ]

    def get(self, row, fold, local=None):
        if local is None:
            x, past, owner = self.base.inputs(row)
            observed, interpolated = [], []
            for j in range(row.target_index - 3, row.target_index):
                with np.load(self.out / "history" / row.event / f"{j}.npz") as f:
                    obs, flag, mean, var = f["x"].astype("f4")
                observed.extend([obs, flag])
                interpolated.extend([mean, var])
            history = torch.cat([x[self.h], torch.from_numpy(np.stack(observed))])
            tensors = [x[self.e], history, torch.from_numpy(np.stack(interpolated))]
            local = (*[v[None].to(self.device) for v in tensors], past, owner)
        with np.load(
            self.out / f"features_{fold}" / row.event / (row.last_input + ".npz")
        ) as f:
            visual, latent = [
                torch.from_numpy(f[key].astype("f4"))[None].to(self.device)
                for key in ("maps", "latent")
            ]
        return (visual, latent), local


def network(data, device):
    torch.manual_seed(4211)
    return BoundaryFusionDecoder(len(data.e), len(data.h) + 12, 64).to(device)


def forward(net, arm, k, visual, local):
    maps, z = visual
    env, h, krig, _, _ = local
    return net(
        maps,
        env,
        torch.cat([h, krig if k else torch.zeros_like(krig)], 1),
        gated=arm in "BD",
        latent=z if arm in "CD" else torch.zeros_like(z),
    )


def train_heads(rows, fold, data, out, epochs, device):
    folder = out / f"decoders_{fold}"
    folder.mkdir(exist_ok=True)
    heads = {}
    for arm, k in ARMS:
        path = folder / f"{arm}{k}.pt"
        net = network(data, device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
        first = 0
        if path.exists():
            ck = torch.load(path, weights_only=True, map_location=device)
            net.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            first = ck["epoch"]
        heads[arm, k] = (net, opt, path, first)
    records = list(rows.itertuples())
    for epoch in range(min(h[-1] for h in heads.values()) + 1, epochs + 1):
        pending = {a: h for a, h in heads.items() if h[-1] < epoch}
        for idx in np.random.default_rng(4211 + epoch).permutation(len(records)):
            row = records[idx]
            visual, local = data.get(row, fold)
            past, owner = local[-2:]
            known = (~past)[None].to(device)
            if not known.any():
                continue
            y = data.base.truth(row, past)[None].to(device)
            owner = owner[None].to(device)
            for (arm, k), (net, opt, _, _) in pending.items():
                opt.zero_grad(set_to_none=True)
                logits = forward(net, arm, k, visual, local)
                loss = objective(logits, y, known) + boundary_loss(logits, owner, y)
                if not torch.isfinite(loss):
                    raise ValueError("Invalid training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        for arm, (net, opt, path, _) in pending.items():
            save(dict(model=net.state_dict(), opt=opt.state_dict(), epoch=epoch), path)
            heads[arm] = (net, opt, path, epoch)
        print(f"fold {fold} epoch {epoch}/{epochs}: {len(pending)} heads", flush=True)


@torch.inference_mode()
def evaluate(rows, role, windows, ref, data, out, device):
    nets = {(f, a, k): network(data, device) for f in (0, 1) for a, k in ARMS}
    for (f, a, k), net in nets.items():
        net.load_state_dict(
            torch.load(
                out / f"decoders_{f}" / f"{a}{k}.pt",
                weights_only=True,
                map_location="cpu",
            )["model"]
        )
        net.eval()
    frames = []
    # Residual support is advanced on every chronological window; report common validation afterwards.
    for event, sub in rows.groupby("event"):
        xy = grid(data.cache / event)
        rr, cc = np.indices(xy.shape[:2])
        blocks = (rr // BLOCK) * (256 // BLOCK) + cc // BLOCK
        previous = {}
        for row in sub.sort_values("target_date").itertuples():
            inputs, local = data.get(row, 0)
            other, _ = data.get(row, 1, local)
            past, owner = local[-2:]
            eligible = owner.numpy() >= 0
            past = past.numpy()
            prob = {"archived": archived_probability(ref, role, row)}
            for a, k in ARMS:
                p = (
                    forward(nets[0, a, k], a, k, inputs, local).sigmoid()
                    + forward(nets[1, a, k], a, k, other, local).sigmoid()
                )[0].cpu().numpy() * 0.5
                if not np.isfinite(p).all():
                    raise ValueError("Nonfinite ensemble")
                p[past] = 0
                prob[f"{a}{k}"] = p
            budget = int((prob["archived"] >= 0.5).sum())
            predictions = {}
            for arm, p in prob.items():
                raw = p >= 0.5
                prior_date, obs = previous.get(arm, (None, None))
                altered = p.astype("f8")
                altered[eligible] += FIXED * krige(
                    obs if prior_date == row.last_input else None, xy[eligible]
                )
                predictions[arm] = dict(
                    raw05=raw,
                    residual_own_area=fixed_area_mask(raw, eligible, altered[eligible]),
                    equal_area=select_area(p, ~past, budget),
                )
            y = data.base.truth(row, torch.from_numpy(past)).numpy()
            for arm, p in prob.items():
                for mode, pred in predictions[arm].items():
                    if mode == "equal_area" and int(pred.sum()) != budget:
                        raise ValueError("Daily area mismatch")
                    frames.append((event, row.target_date, arm, mode, *counts(pred, y)))
                previous[arm] = (
                    row.target_date,
                    support(xy, blocks, eligible, y.astype(float) - p),
                )
    df = pd.DataFrame(
        frames, columns=["event", "date", "arm", "mode", "tp", "fp", "fn"]
    )
    if role == "val":
        keys = windows["val_common"].set_index(["event", "target_date"]).index
        df = df[df.set_index(["event", "date"]).index.isin(keys)].copy()
    archived = pd.read_csv(ref / f"{role}_frames.csv", dtype={"event": str})
    archived = archived[archived.arm.eq("boundary_afba")].set_index(
        ["event", "date"], verify_integrity=True
    )
    raw = df[df.arm.eq("archived") & df["mode"].eq("raw05")].set_index(
        ["event", "date"], verify_integrity=True
    )
    pd.testing.assert_frame_equal(
        raw[["tp", "fp", "fn"]], archived.loc[raw.index, ["tp", "fp", "fn"]]
    )
    return df


def report(df, role, out):
    union = df.tp + df.fp + df.fn
    df["iou"] = (df.tp / union.where(union > 0)).fillna(1.0)
    df.to_csv(out / f"{role}_frames.csv", index=False)
    reports = []
    for cohort, g in [("all", df), ("growth", df[df.tp + df.fn > 0])]:
        per = (
            g.groupby(["arm", "mode", "event"])
            .agg(
                iou=("iou", "mean"),
                tp=("tp", "sum"),
                fp=("fp", "sum"),
                fn=("fn", "sum"),
                windows=("date", "size"),
            )
            .reset_index()
        )
        per.to_csv(out / f"{role}_{cohort}_events.csv", index=False)
        s = (
            per.groupby(["arm", "mode"])
            .agg(
                macro=("iou", "mean"),
                events=("event", "size"),
                windows=("windows", "sum"),
                tp=("tp", "sum"),
                fp=("fp", "sum"),
                fn=("fn", "sum"),
            )
            .reset_index()
        )
        s["pooled"] = s.tp / (s.tp + s.fp + s.fn)
        s["IoU (pooled IoU)"] = [
            f"{a:.2%} ({b:.2%})" for a, b in zip(s.macro, s.pooled)
        ]
        reports.append(s.assign(cohort=cohort))
    summary = pd.concat(reports)
    summary.to_csv(out / f"{role}_summary.csv", index=False)
    diffs = []
    for (cohort, mode), g in summary.groupby(["cohort", "mode"]):
        s = g.set_index("arm")
        pairs = [
            (f"{a}{k}", f"{b}{k}") for k in (0, 1) for a, b in ("BA", "DC", "CA", "DB")
        ]
        pairs += [(a + "1", a + "0") for a in "ABCD"] + [
            (a, "archived") for a in s.index if a != "archived"
        ]
        if "retrained_minus6" in s.index:
            pairs += [(a + str(k), "retrained_minus6") for a, k in ARMS]
        for a, b in pairs:
            d = (
                s.loc[a, ["macro", "pooled", "tp", "fp", "fn"]]
                - s.loc[b, ["macro", "pooled", "tp", "fp", "fn"]]
            )
            diffs.append(
                (cohort, mode, a, b, 100 * d.macro, 100 * d.pooled, d.tp, d.fp, d.fn)
            )
    pd.DataFrame(
        diffs,
        columns=[
            "cohort",
            "mode",
            "arm",
            "reference",
            "delta_macro_pp",
            "delta_pooled_pp",
            "delta_tp",
            "delta_fp",
            "delta_fn",
        ],
    ).to_csv(out / f"{role}_contrasts.csv", index=False)
    print(
        summary[
            [
                "cohort",
                "mode",
                "arm",
                "events",
                "windows",
                "IoU (pooled IoU)",
                "fp",
                "fn",
            ]
        ].to_string(index=False)
    )


def execute(ref, out, reduced_run, epochs, device):
    cfg = json.loads((ref / "sources.json").read_text())
    prep, clean = Path(cfg["prep"]), Path(cfg["clean"])
    variant = reduced_run or ref
    if reduced_run:
        reduced = json.loads((variant / "settings.json").read_text())
        if (
            not (variant / "comparison.csv").exists()
            or not Path(reduced["reference"]).parent.samefile(ref)
            or reduced["train_sha256"] != sha(ref / "training_windows.csv")
        ):
            raise ValueError(
                "Expected completed minus-six run derived from this forecast"
            )
    for p, key in (
        (clean / "best.pt", "vit_sha256"),
        (clean / "split.csv", "split_sha256"),
        (prep / "code/assets/windows.csv.gz", "window_sha256"),
    ):
        if sha(p) != cfg[key]:
            raise ValueError(f"Changed source: {p}")
    windows = load_windows(ref, prep, clean)
    tr = windows["train"]
    if not tr.fold.eq(tr.component.map(fold_assignment(tr))).all():
        raise ValueError("Unexpected source fold assignment")
    config = dict(
        reference=str(ref.resolve()),
        variant=str(variant.resolve()),
        epochs=epochs,
        sources=sha(ref / "sources.json"),
        training=sha(ref / "training_windows.csv"),
        encoders=[sha(variant / f"fold_{f}" / "last.pt") for f in (0, 1)],
        norms=[sha(variant / f"fold_{f}" / "norm.npz") for f in (0, 1)],
        code={
            p.name: sha(p)
            for p in [Path(__file__), HERE / "decoder.py", HERE / "advance.py"]
        },
    )
    path = out / "settings.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Changed inputs or code; choose a fresh output")
    path.write_text(json.dumps(config, indent=2))
    print(
        "GPU",
        torch.cuda.get_device_name(0) if device == "cuda" else device,
        "Output",
        out,
        flush=True,
    )
    cache = prep / "cache"
    vp = out / "variogram.json"
    if not vp.exists():
        params = fit_variogram(
            samples(*pair(cache / e, j))[2] for e, j in transitions(tr)
        )
        vp.write_text(json.dumps(params.tolist()))
    params = json.loads(vp.read_text())
    cfg = (variant, clean, bool(reduced_run))
    prepare_history(tr, cache, out, params)
    for fold in (0, 1):
        hold = tr[tr.fold == fold]
        prepare_vit(hold, ["train"], cfg, fold, out, device)
        train_heads(
            hold,
            fold,
            Inputs(hold, cache, out, bool(reduced_run), device),
            out,
            epochs,
            device,
        )
    for role in ("val", "test"):
        w = windows[role]
        prepare_history(w, cache, out, params)
        for fold in (0, 1):
            prepare_vit(
                w, ["val" if role == "val" else "test_ba"], cfg, fold, out, device
            )
        df = evaluate(
            w,
            role,
            windows,
            ref,
            Inputs(w, cache, out, bool(reduced_run), device),
            out,
            device,
        )
        if role == "test" and reduced_run:
            prior = pd.read_csv(reduced_run / "paired_dates.csv", dtype={"event": str})
            prior = prior[prior.arm.eq("retrained_minus6")].copy()
            prior["mode"] = "residual_own_area"
            index = ["event", "date"]
            observed = (
                df[df.arm.eq("archived") & df["mode"].eq("residual_own_area")]
                .set_index(index)
                .sort_index()
            )
            reduced = prior.set_index(index, verify_integrity=True).sort_index()
            pd.testing.assert_series_equal(
                observed.tp + observed.fn, reduced.tp + reduced.fn
            )
            df = pd.concat([df, prior[df.columns]], ignore_index=True)
        report(df, role, out)


if __name__ == "__main__":
    import fcntl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--minus-six", type=Path)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.reference, args.output, args.minus_six, args.epochs, "cuda")
