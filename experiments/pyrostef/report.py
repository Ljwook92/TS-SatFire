"""Summarize completed full runs separately from the smoke test."""

from pathlib import Path
import json, statistics as st

metrics = ["f1", "iou", "macro_f1", "precision", "recall"]
rows = []
for seed in (7, 17, 29, 42, 101):
    p = Path(f"seed{seed}/run_summary.json")
    if not p.is_file():
        print("pending", seed)
        continue
    obj = json.loads(p.read_text())
    test = obj["evaluations"]["test"]
    size = json.loads(Path("manifest/summary.json").read_text())["test"]
    if (
        obj["train_config"]["seed"] != seed
        or obj["train_config"]["epochs"] != 60
        or test["n_windows"] != size["retained"]
        or test["n_fires"] != size["fires"]
    ):
        raise ValueError(f"Run mismatch at {p}")
    rows.append([test[k] * 100 for k in metrics])
    print(
        seed,
        "epoch",
        obj["best_epoch"],
        "threshold",
        round(obj["selected_threshold"], 2),
        dict(zip(metrics, [round(x, 3) for x in rows[-1]])),
    )
if len(rows) == 5:
    print("Reconstructed split, percent, mean +/- sample SD")
    for k, v in zip(metrics, zip(*rows)):
        print(k, round(st.mean(v), 3), "+/-", round(st.stdev(v), 3))
