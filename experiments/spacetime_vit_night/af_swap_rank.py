"""Exchange only the AF probability map of the frozen official TS4 spread CNN."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from official_af_ba_arms import read_windows
from segment_counts_ts4 import segments

ARMS = ("AF_base", "AF_raw", "AF_aux", "AF_raw_aux")
DIST_BIN = 0.25  # km
SCORE_BIN = 0.025  # absolute probability
PAIR_COLS = [
    "event",
    "date",
    "segment",
    "positive_pixel",
    "control_pixel",
    "positive_km",
    "control_km",
    "old_positive",
    "old_control",
    "new_positive",
    "new_control",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(net, checkpoint, device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["model"])
    return net.to(device).eval()


def input_indices(data, rows, *, masked_history=False):
    requested = set(zip(rows.event, rows.last_input))
    lookup = {}
    for i, (event, _, w) in enumerate(data.windows):
        key = (event, w[-1].date)
        if key not in requested:
            continue
        for lag, row in enumerate(reversed(w)):
            if row is None and masked_history and lag >= 4:
                continue
            if row is None or pd.Timestamp(w[-1].date) - pd.Timestamp(row.date) != pd.Timedelta(
                days=lag
            ):
                raise ValueError(f"Nonconsecutive AF input: {key}")
        if key in lookup:
            raise ValueError(f"Duplicate AF window: {key}")
        lookup[key] = i
    if set(lookup) != requested or len(rows) != len(requested):
        raise ValueError("AF windows do not match the forecast issue dates")
    return lookup


def last_af(net, x, device):
    p = net(x.unsqueeze(0).to(device))[0, -1, 0].sigmoid().cpu().numpy()
    if p.shape != (256, 256) or not np.isfinite(p).all():
        raise ValueError("Invalid AF probability")
    return p


def counts(pred, truth):
    return dict(
        tp=int((pred & truth).sum()), fp=int((pred & ~truth).sum()), fn=int((~pred & truth).sum())
    )


def ratios(tp, fp, fn):
    union = tp + fp + fn
    return (tp / union if union else 1.0, 2 * tp / (union + tp) if union else 1.0)


def summarize(group):
    g = group.copy()
    g["iou"], g["f1"] = zip(*(ratios(r.tp, r.fp, r.fn) for r in g.itertuples()))
    macro = g.groupby("event")[["iou", "f1"]].mean().mean()
    tp, fp, fn = g[["tp", "fp", "fn"]].sum()
    pi, pf = ratios(tp, fp, fn)
    return dict(
        events=g.event.nunique(),
        windows=len(g),
        macro_iou=macro.iou,
        pooled_iou=pi,
        macro_f1=macro.f1,
        pooled_f1=pf,
        tp=tp,
        fp=fp,
        fn=fn,
    )


def select_af(task, cache, run, reference, val, out, device):
    frames = []
    for arm in ARMS:
        net = load_model(task.TaskViT(), run / arm / "best.pt", device)
        data = task.Images(cache, run / "extra", "val", arm, "dense")
        idx = input_indices(data, val)
        for (event, day), i in sorted(idx.items()):
            x, y, k, *_ = data[i]
            m, truth = k[-1, 0].numpy(), y[-1, 0].numpy()
            probs = {arm: last_af(net, x, device)}
            if arm == ARMS[0]:
                probs["old_AF"] = np.load(reference / "inputs" / event / (day + ".npy"))[0]
            for name, p in probs.items():
                frames.append(
                    dict(
                        event=event,
                        date=day,
                        arm=name,
                        known=int(m.sum()),
                        **counts((p >= 0.5) & m, truth & m),
                    )
                )
    f = pd.DataFrame(frames)
    f.to_csv(out / "validation_af_frames.csv", index=False)
    support = f.assign(positives=f.tp + f.fn).groupby(["event", "date"])
    if (
        not (support.size() == len(ARMS) + 1).all()
        or (support[["known", "positives"]].nunique() != 1).any().any()
    ):
        raise ValueError("AF validation support differs between arms")
    scored = f[f.known > 0]
    scores = pd.DataFrame([dict(arm=name, **summarize(g)) for name, g in scored.groupby("arm")])
    scores.to_csv(out / "validation_af_selection.csv", index=False)
    # No forecast or official test outcomes are used to select the replacement.
    candidates = scores[scores.arm.isin(ARMS)]
    if set(candidates.arm) != set(ARMS) or scores.events.min() < 1:
        raise ValueError("Missing AF validation support")
    return (
        candidates.sort_values(["macro_iou", "pooled_iou", "arm"], ascending=[False, False, True])
        .iloc[0]
        .arm
    )


def equal_area(score, past, archive):
    eligible = np.flatnonzero(~past)
    k = int(archive.sum())
    if (archive & past).any():
        raise ValueError("Baseline includes an already burned pixel")
    # Retain archived members first on exact score ties, then row-major index.
    order = np.lexsort((eligible, ~archive.flat[eligible], -score.flat[eligible]))
    pred = np.zeros_like(past)
    pred.flat[eligible[order[:k]]] = True
    if pred.sum() != k:
        raise ValueError("Daily area mismatch")
    return pred


def match_pixels(owner, past, dist, old, truth):
    pos, seg = segments(owner, past)
    if not len(pos):
        return []
    d = np.floor(dist.flat[pos] / DIST_BIN).astype(int)
    s = np.floor(old.flat[pos] / SCORE_BIN).astype(int)
    order = np.lexsort((pos, s, d, seg))
    keys = np.column_stack((seg[order], d[order], s[order]))
    cuts = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
    pairs = []
    for group in np.split(order, cuts):
        cells = pos[group]
        burnt = truth.flat[cells]
        negatives = cells[~burnt]
        for a in cells[burnt]:
            if not len(negatives):
                break
            # Nearest remaining geographic neighbor, row-major tie break.
            rr, cc = np.unravel_index(negatives, past.shape)
            r, c = np.unravel_index(a, past.shape)
            j = np.argmin((rr - r) ** 2 + (cc - c) ** 2)
            pairs.append((int(seg[group[0]]), a, negatives[j]))
            negatives = np.delete(negatives, j)
    return pairs


def pair_summary(p):
    a = p.old_positive - p.old_control
    b = p.new_positive - p.new_control
    old = (a > 0).astype(float) + (a == 0) * 0.5
    new = (b > 0).astype(float) + (b == 0) * 0.5
    return dict(
        pairs=len(p),
        events=p.event.nunique(),
        windows=len(p[["event", "date"]].drop_duplicates()),
        old_win_rate=old.mean(),
        new_win_rate=new.mean(),
        delta_win_pp=100 * (new - old).mean(),
        improved_order=int((new > old).sum()),
        worsened_order=int((new < old).sum()),
        unchanged_order=int((new == old).sum()),
        mean_margin_change=(b - a).mean(),
    )


def forecast(
    original, task, arm, cache, run, ref, prep, rows, device, *, net=None, raw=False, af_data=None
):
    if net is None:
        net = load_model(task.TaskViT(), run / arm / "best.pt", device)
    cnn = load_model(original.SpreadCNN(), ref / "boundary_afba/best.pt", device)
    data = (
        af_data
        if af_data is not None
        else task.Images(cache, run / "extra", "test_ba", arm, "dense")
    )
    idx = input_indices(data, rows, masked_history=af_data is not None)
    ds = original.Forecasts(rows, prep / "cache", ref / "inputs", True)
    archived = pd.read_csv(ref / "test_frames.csv", dtype={"event": str})
    archived = archived[archived.arm == "boundary_afba"].set_index(
        ["event", "date"], verify_integrity=True
    )
    frames, details, coverage = [], [], []
    for n, r in enumerate(ds.rows, 1):
        x, past_tensor, owner = ds.inputs(r)
        if x.shape != (86, 256, 256):
            raise ValueError("Unexpected CNN input schema")
        past = past_tensor.numpy()
        image = data[idx[r.event, r.last_input]][0]
        new_af = last_af(net, image, device)
        a = x.unsqueeze(0).to(device)

        def predict():
            return cnn(a)[0].sigmoid().cpu().numpy()

        before = predict()
        a[0, -2].copy_(torch.from_numpy(new_af).to(device))
        after = predict()
        with np.load(ref / "boundary_afba/maps/test" / r.event / (r.target_date + ".npz")) as z:
            if (str(z["issued"]), str(z["target"])) != (r.last_input, r.target_date):
                raise ValueError("Wrong archived date")
            old = z["probability"]
            baseline = np.unpackbits(z["prediction"], axis=-1).astype(bool)
        if not np.array_equal(old >= 0.5, baseline) or not np.isfinite(after).all():
            raise ValueError("Invalid probabilities or archive")
        residual = np.abs(old[~past] - before[~past])
        drift = float(residual.max(initial=0))
        if not np.isfinite(drift) or drift > 0.005:
            raise ValueError(f"Frozen CNN replay disagrees at {r.event}/{r.target_date}: {drift}")
        # Anchor the paired GPU replay difference to the official archive. Identical AF
        # must reproduce every original pixel, including floating-point ties.
        new = old.astype("f8") + (after.astype("f8") - before)
        proposed = equal_area(new, past, baseline)
        truth = ds.truth(r, past_tensor).numpy()
        base = counts(baseline, truth)
        if base != archived.loc[(r.event, r.target_date), list(base)].to_dict():
            raise ValueError("Official per-date counts differ")
        identifiers = dict(event=r.event, date=r.target_date)
        for arm_name, pred in (("old_AF", baseline), ("new_AF", proposed)):
            frames.append(dict(**identifiers, arm=arm_name, **counts(pred, truth)))
        if raw:
            frames.append(
                dict(**identifiers, arm="new_AF_raw05", **counts((new >= 0.5) & ~past, truth))
            )
        dist = np.expm1(x[63].numpy())
        matches = match_pixels(owner.numpy(), past, dist, old, truth)
        for segment, i, j in matches:
            details.append(
                (
                    r.event,
                    r.target_date,
                    segment,
                    i,
                    j,
                    dist.flat[i],
                    dist.flat[j],
                    old.flat[i],
                    old.flat[j],
                    new.flat[i],
                    new.flat[j],
                )
            )
        coverage.append(
            dict(
                **identifiers,
                actual=int(truth.sum()),
                actual_within_4km=int((truth & (owner.numpy() >= 0)).sum()),
                matched=len(matches),
                fixed_pixels=int(proposed.sum()),
                replay_max_abs=drift,
                gained=int((truth & proposed & ~baseline).sum()),
                lost=int((truth & ~proposed & baseline).sum()),
            )
        )
        if n % 100 == 0:
            print(f"Scored {n}/{len(rows)}", flush=True)
    return pd.DataFrame(frames), pd.DataFrame(details, columns=PAIR_COLS), pd.DataFrame(coverage)


def report(f, p, coverage, out):
    f.to_csv(out / "spread_frames.csv", index=False)
    p.to_csv(out / "matched_pixels.csv.gz", index=False)
    coverage.to_csv(out / "match_coverage.csv", index=False)
    overall = []
    event_rows = []
    for cohort, sub in (("all", f), ("growth", f[f.tp + f.fn > 0])):
        for arm, g in sub.groupby("arm", sort=False):
            overall.append(dict(cohort=cohort, arm=arm, **summarize(g)))
            event_rows.extend(
                dict(cohort=cohort, arm=arm, event=e, **summarize(h)) for e, h in g.groupby("event")
            )
    s = pd.DataFrame(overall)
    for metric in ("macro_iou", "pooled_iou", "macro_f1", "pooled_f1", "fp", "fn"):
        factor = 1 if metric in ("fp", "fn") else 100
        s["delta_" + metric] = (
            s[metric] - s.cohort.map(s[s.arm == "old_AF"].set_index("cohort")[metric])
        ) * factor
    s.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(event_rows).to_csv(out / "events.csv", index=False)
    for m in ("iou", "f1"):
        s[m.upper()] = [f"{a:.2%} ({b:.2%})" for a, b in zip(s["macro_" + m], s["pooled_" + m])]
    print(
        s[
            ["cohort", "arm", "events", "windows", "IOU", "F1", "fp", "fn", "delta_fp", "delta_fn"]
        ].to_string(index=False)
    )
    by_event = pd.DataFrame([dict(event=e, **pair_summary(g)) for e, g in p.groupby("event")])
    by_event.to_csv(out / "pair_events.csv", index=False)
    result = dict(**pair_summary(p), eligible_growth=int(coverage.actual_within_4km.sum()))
    pd.DataFrame([result]).to_csv(out / "pair_summary.csv", index=False)
    print("Matched pairs (ties score 0.5):", result, flush=True)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("af_run", nargs="?", type=Path)
    args = ap.parse_args()
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    ref = args.reference
    clean = Path((ref / "clean_source").read_text().strip())
    run = args.af_run
    if run is None:
        possible = sorted(clean.glob("ts2-task-vit-*/settings.json"))
        if len(possible) != 1:
            ap.error(
                f"Specify the current AF run folder as the second argument. Candidates: {[str(p.parent) for p in possible]}"
            )
        run = possible[0].parent
    cfg = json.loads((run / "settings.json").read_text())
    sources = json.loads((ref / "sources.json").read_text())
    if (
        Path(cfg["clean"]).resolve() != clean.resolve()
        or digest(clean / "split.csv") != sources["split_sha256"]
    ):
        raise ValueError("AF and spread training splits do not match")
    for arm in ARMS:
        if not (run / arm / "best.pt").is_file():
            raise ValueError(f"AF training still incomplete: {run/arm}")
    code = run / "code/spacetime_vit_night"
    sys.path.insert(0, str(code))
    import task_specific_ts2 as task

    if Path(task.__file__).resolve() != (code / "task_specific_ts2.py").resolve():
        raise ValueError("Wrong AF model snapshot")
    sys.path.insert(0, str(ref))
    import spread_afba as original

    if Path(original.__file__).resolve() != (ref / "spread_afba.py").resolve():
        raise ValueError("Wrong forecast snapshot")
    prep = Path(sources["prep"])
    val = read_windows(ref, "val_windows.csv", (13, 226))
    cache = clean / "cache"
    out = Path(tempfile.mkdtemp(prefix="official-af-swap-", dir=run))
    print("Output:", out, flush=True)
    arm = select_af(task, cache, run, ref, val, out, "cuda")
    checkpoint = run / arm / "best.pt"
    selection = dict(
        selected=arm,
        af_sha256=digest(checkpoint),
        cnn_sha256=digest(ref / "boundary_afba/best.pt"),
        rule="last-input validation AF event macro IoU; ties by pooled IoU then arm name",
        validation_windows=len(val),
        split_sha256=sources["split_sha256"],
    )
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    print("Validation-selected AF:", arm, flush=True)
    test = read_windows(ref, "test_windows.csv", (24, 730))
    train = read_windows(ref, "training_windows.csv", (102, 1408))
    for key in ("component", "event"):
        groups = [set(f[key].astype(str)) for f in (train, val, test)]
        if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Overlapping partitions: " + key)
    growing = test[test.nan_zero_positives > 0]
    if (growing.event.nunique(), len(growing)) != (21, 551):
        raise ValueError("Unexpected growth cohort")
    result = forecast(original, task, arm, cache, run, ref, prep, test, "cuda")
    frames = result[0]
    totals = frames[frames.arm == "old_AF"][["tp", "fp", "fn"]].sum().tolist()
    if totals != [21438, 37776, 24733]:
        raise ValueError(f"Official baseline not reproduced: {totals}")
    report(*result, out)
    print("Results:", out, flush=True)


if __name__ == "__main__":
    main()
