"""Read a reconstruction with upstream code and independently check sample labels."""

import csv, json, sys
from pathlib import Path
from pyrostef.data.manifest import load_manifest
from pyrostef.data.windows import build_label
from pyrostef.data.normalize import unique_history_days

root, out = map(Path, sys.argv[1:])
m = load_manifest(out / "windows.json", root)
s = json.loads((out / "summary.json").read_text())
with (out / "audit.csv").open() as f:
    audit = {r["target_key"]: r for r in csv.DictReader(f) if r["keep"] == "True"}
for split, rows in m.rows.items():
    keys = {r["target_key"] for r in rows}
    if (
        len(keys) != len(rows)
        or keys != {k for k, a in audit.items() if a["split"] == split}
        or len(rows) != s[split]["retained"]
    ):
        raise ValueError(f"Unexpected manifest membership in {split}")
    for r in rows:
        paths = m.fires[r["fire_id"]]["day_files"]
        i = r["label_idx"]
        if (
            i < 6
            or i >= len(paths)
            or Path(paths[i]).name[:10] != audit[r["target_key"]]["target_date"]
        ):
            raise ValueError(r)
    for r in (rows[0], rows[len(rows) // 2], rows[-1]):
        y = build_label(m.fires[r["fire_id"]], r)
        if y.shape != (256, 256) or y.sum() != int(audit[r["target_key"]]["pixels"]):
            raise ValueError(r)
    print(split, s[split])
print("Training history days", len(unique_history_days(m.rows["train"], m.fires, 6)))
print(
    "PASS upstream manifest reader and nine label checks. Reconstructed, not author verified."
)
