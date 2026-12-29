"""Reconstruct PyroSTEF TS6 candidates from the TS-SatFire spread roster."""

from pathlib import Path
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import argparse, csv, hashlib, json
import numpy as np
import rasterio

HERE = Path(__file__).resolve().parent


def scan(item):
    event, split, folder = item
    files = sorted((folder / "VIIRS_Day").glob("*.tif"))
    if not files:
        raise ValueError(f"No VIIRS_Day data for {event}")
    ordinal = [date.fromisoformat(f.name[:10]).toordinal() for f in files]
    if ordinal != sorted(set(ordinal)):
        raise ValueError(f"Duplicate or unordered dates in {event}")
    history = deque(maxlen=7)
    rows = []
    prev = None
    for i, f in enumerate(files):
        with rasterio.open(f) as s:
            h, w = s.shape
            ba = np.isfinite(s.read(8).astype(np.float32)) if s.count >= 8 else None
        valid = ba is not None and bool(ba.any())
        history.append(h >= 256 and w >= 256)
        if i >= 6:
            eligible = all(history) and prev is not None and valid
            n = 0
            if eligible:
                if prev.shape != ba.shape:
                    raise ValueError(f"BA grid shape changed at {f}")
                y, x = (h - 256) // 2, (w - 256) // 2
                n = int((ba & ~prev)[y : y + 256, x : x + 256].sum())
            rows.append(
                dict(
                    split=split,
                    fire_id=event,
                    label_idx=i,
                    target_key=f"{split}|{event}|{i}",
                    target_date=f.name[:10],
                    eligible=eligible,
                    pixels=n if eligible else None,
                    positive=eligible and n >= 3,
                    gap=ordinal[i] - ordinal[i - 6] > 6,
                )
            )
        prev = ba if valid else None
    return rows, [str(f.relative_to(folder)) for f in files]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spread", type=Path, required=True)
    opt = ap.parse_args()
    root = opt.data_root.resolve()
    roles = {}
    expected = {}
    with opt.spread.open() as f:
        for row in csv.DictReader(f):
            if int(row["ts"]) != 6:
                continue
            event = row["event"]
            split = {"train": "train", "val": "val", "test_ba": "test"}[row["role"]]
            if roles.setdefault(event, split) != split:
                raise ValueError("Cross-split fire")
            key = (event, int(row["target_index"]))
            if key in expected:
                raise ValueError("Duplicate index")
            expected[key] = row["target_date"]
    roster = [dict(fire_id=e, split=s) for e, s in roles.items()]
    ids = set(roles)
    if len(expected) != 2429 or Counter(roles.values()) != dict(
        train=112, val=13, test=24
    ):
        raise ValueError("Expected complete TS6 spread inventory")
    dirs = {}
    for p in root.rglob("VIIRS_Day"):
        e = p.parent.name
        if e in ids:
            if e in dirs:
                raise ValueError(f"Duplicate folder for {e}")
            dirs[e] = p.parent
    missing = ids - set(dirs)
    if missing:
        raise ValueError(
            f"Check --data-root, missing {len(missing)} fires including {sorted(missing)[:3]}"
        )
    items = sorted(
        (r["fire_id"], r["split"], dirs[r["fire_id"]])
        for r in roster
        if r["fire_id"] in dirs
    )
    rng = np.random.default_rng(42)
    windows = []
    fires = {}
    audit = []
    with ThreadPoolExecutor(opt.workers) as pool:
        for j, ((e, split, folder), (rows, files)) in enumerate(
            zip(items, pool.map(scan, items)), 1
        ):
            if j % 20 == 0:
                print("Scanned", j, flush=True)
            for r in rows:
                r["keep"] = bool(
                    r["eligible"]
                    and (split != "train" or r["positive"] or rng.random() < 0.4)
                )
                audit.append(r)
                if r["keep"]:
                    windows.append(
                        {
                            k: r[k]
                            for k in ("split", "fire_id", "label_idx", "target_key")
                        }
                    )
                    fires[e] = dict(
                        fire_dir=str(folder.relative_to(root)), day_files=files
                    )
    if {(r["fire_id"], r["label_idx"]): r["target_date"] for r in audit} != expected:
        raise ValueError("Source dates do not match raw observations")
    summary = {}
    for s in ["train", "val", "test"]:
        candidates = [r for r in audit if r["split"] == s]
        keep = [r for r in candidates if r["keep"]]
        if not keep:
            raise ValueError(f"Empty {s}")
        summary[s] = dict(
            candidates=len(candidates),
            eligible=sum(r["eligible"] for r in candidates),
            retained=len(keep),
            fires=len({r["fire_id"] for r in keep}),
            positive=sum(r["positive"] for r in keep),
            gap=sum(r["gap"] for r in keep),
            pixels=sum(r["pixels"] for r in keep),
        )
    print(json.dumps(summary, indent=2))
    doc = dict(
        windows=windows,
        fires=fires,
        provenance="Reconstructed TS6. Full-frame finite BA at L-1 and L. Sorted fire ID and day. NumPy PCG64 seed 42 for eligible training negatives only.",
    )
    blob = json.dumps(doc, indent=1) + "\n"
    print(
        "Reconstruction only. Published retained counts 983 / 135 / 561. No forced counts or inferred test subsets."
    )
    out = opt.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / "windows.json").open("x") as f:
        f.write(blob)
    with (out / "audit.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(audit[0]))
        wr.writeheader()
        wr.writerows(audit)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SHA256", hashlib.sha256(blob.encode()).hexdigest())


if __name__ == "__main__":
    main()
