"""Reader for the original uncompressed 64x64 NDWS FloatList TFRecords."""

import struct
from pathlib import Path

import numpy as np

ENV = "elevation pdsi NDVI pr sph th tmmn tmmx vs erc population".split()
FIELDS = ENV + ["PrevFireMask", "FireMask"]
SIZE = 213297
COUNTS = {"train": 14979, "eval": 1877, "test": 1689}


def records(root, split):
    files = sorted(
        Path(root).expanduser().glob(f"next_day_wildfire_spread_{split}_*.tfrecord")
    )
    ids = []
    for f in files:
        n, rem = divmod(f.stat().st_size, SIZE + 16)
        if rem:
            raise ValueError(f"Unexpected NDWS record length in {f}")
        ids.extend((f, i * (SIZE + 16)) for i in range(n))
    if len(ids) != COUNTS[split]:
        raise ValueError(f"{split}: expected {COUNTS[split]}, found {len(ids)}")
    return ids


def read(item):
    f, off = item
    with f.open("rb") as stream:
        stream.seek(off)
        data = stream.read(SIZE + 16)
    if (
        len(data) != SIZE + 16
        or struct.unpack_from("<Q", data)[0] != SIZE
        or data[12:16] != b"\x0a\xad\x82\x0d"
    ):
        raise ValueError(f"Invalid Example header at {item}")
    # Each Features map entry holds a short ASCII key and 4096 packed float32s.
    fields = {}
    start = 16
    for _ in range(13):
        if data[start] != 10 or data[start + 4] != 10:
            raise ValueError("Invalid map entry")
        k = data[start + 5]
        key = data[start + 6 : start + 6 + k].decode("ascii")
        p = start + 6 + k
        if data[p : p + 12] != b"\x12\x88\x80\x01\x12\x84\x80\x01\x0a\x80\x80\x01":
            raise ValueError(f"Unexpected FloatList at {item}")
        fields[key] = np.frombuffer(
            data, dtype="<f4", count=4096, offset=p + 12
        ).reshape(64, 64)
        start = p + 12 + 16384
    if fields.keys() != set(FIELDS) or start != SIZE + 12:
        raise ValueError(f"Unexpected features at {item}")
    return fields


def audit(root):
    for split in COUNTS:
        ids = records(root, split)
        matrix = np.zeros((3, 3), dtype=np.int64)
        for item in ids:
            d = read(item)
            a, b = d["PrevFireMask"], d["FireMask"]
            for z in (a, b):
                if not ((z == -1) | (z == 0) | (z == 1)).all():
                    raise ValueError(item)
            matrix += np.bincount(
                ((a + 1) * 3 + (b + 1)).astype("int32").ravel(), minlength=9
            ).reshape(3, 3)
        print(
            split, len(ids), "rows=t, columns=t+1, order [-1,0,1]\n", matrix, flush=True
        )


if __name__ == "__main__":
    import sys

    audit(sys.argv[1])
