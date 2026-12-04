"""Resume a TS4 fusion run on one GPU, using the saved d7697b1 training code.

Run the existing environment's Python with -u parallel.py RUN --check first.
After the original trainer exits, repeat without --check. Do not put this file
inside RUN/code. A normal sequential run.sh resume remains possible.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ARMS = ("sum", "spatial_gate")
SNAPSHOT = {
    "run.py": "269aa0d62397606ca4738a09d5479164dfe0976b4f4b801d23529fe684481838",
    "inputs.py": "a5cf5bfd6400ab53c589ddb241b00455e6d66bd1f3ee36e9d05e65eb1713ab25",
    "network.py": "6299a8d25ef366074dfdc638332c1f04d20077586ccd6492d0dea6434f30c293",
}


def config(out):
    cfg = json.loads((out / "config.json").read_text())
    if (
        cfg["lengths"] != [4]
        or cfg["modes"] != list(ARMS)
        or cfg["batch"] != 1
        or cfg["seed"] != 4211
        or cfg["temporal"] not in ("mean", "mean_last", "mean_last_previous")
    ):
        raise ValueError("Expected the original single-length TS4 fusion configuration")
    assets = Path(cfg["paths"]["assets"])
    paths = [
        Path(cfg["paths"]["clean"]) / "split.csv",
        assets / "boundary_gpu/assets/windows.csv.gz",
        assets / "boundary_gpu/assets/firms.csv.gz",
        assets / "spacetime_vit/assets/af_thresholds.json",
        assets / "spacetime_vit_night/official_af_hashes.csv",
        *sorted((out / "code").glob("*.py")),
    ]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    approved = SNAPSHOT.copy()
    if hashes.get("run.py") == "7fa9738291fa4657642714e73bad2e372e3da7c8f0d9c3b3cfccfc9e4272be94":
        approved.update({"run.py": hashes["run.py"], "recover_test.py": "eeab00e1444451c295ed1dfa670547b16170df21defbcc66d232fb8560d47742"})
    if hashes != cfg["hashes"] or any(hashes.get(k) != v for k, v in approved.items()):
        raise ValueError("Saved source or assets differ from the original fusion run")
    for name in [
        "cache/complete",
        "ts4/stats.npy",
        "ts4/vit/last.pt",
        "ts4/vit/best.pt",
    ]:
        if not (out / name).is_file():
            raise FileNotFoundError(f"Missing {name}. Wait for a complete ViT epoch.")
    return cfg


def runner(out):
    sys.path.insert(0, str(out / "code"))
    import run

    run.torch.set_num_threads(4)
    run.torch.backends.mha.set_fastpath_enabled(False)
    return run


def progress(r, out, cfg, mode):
    folder = out / "ts4" / mode
    last = folder / "last.pt"
    if not last.exists():
        if (folder / "best.pt").exists() or (folder / "history.csv").exists():
            raise ValueError(f"Missing {last} in a previously started stage")
        return 0
    ck = r.load(last)
    stage = "vit" if mode == "vit" else "spread"
    temporal = None if mode == "vit" else cfg["temporal"]
    expected = (4, stage, mode, temporal)
    for saved in [ck, r.load(folder / "best.pt")]:
        if tuple(saved[k] for k in ["ts", "stage", "mode", "temporal"]) != expected:
            raise ValueError(f"Wrong checkpoint in {folder}")
    n = len(ck["history"])
    if (
        not (1 <= n <= limit(cfg, mode))
        or ck["history"][-1]["epoch"] != n
        or "optimizer" not in ck
    ):
        raise ValueError(f"Invalid epoch or optimizer in {last}")
    return n


def limit(cfg, mode):
    return cfg["vit_epochs" if mode == "vit" else "epochs"]


def train(out, mode, device="cuda"):
    cfg = config(out)
    r = runner(out)
    if mode != "vit" and progress(r, out, cfg, "vit") != cfg["vit_epochs"]:
        raise ValueError("ViT pretraining incomplete")
    w = r.d.setup(*(Path(cfg["paths"][k]) for k in ("raw", "clean", "assets")))
    stats = r.np.load(out / "ts4/stats.npy")
    train, val = [
        r.d.Samples(w[(w.ts == 4) & (w.role == k)], out / "cache", stats, 4)
        for k in ("train", "val")
    ]
    r.torch.manual_seed(cfg["seed"])
    model = r.FireViT(4)
    if mode != "vit":
        model.load_state_dict(r.load(out / "ts4/vit/best.pt")["model"])
        r.torch.manual_seed(cfg["seed"])
        model = r.SpreadUNet(model, temporal_mode=cfg["temporal"], fusion=mode)
    r.fit(
        model,
        train,
        val,
        device,
        "vit" if mode == "vit" else "spread",
        out / "ts4" / mode,
        limit(cfg, mode),
    )


def launch(out, lock, modes):
    # Each child inherits the same locked file description, even if the parent exits.
    workers = []
    try:
        for mode in modes:
            print("Starting", mode, flush=True)
            workers.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-c",
                        "import runpy,sys,pathlib; runpy.run_path(sys.argv[1])['train'](pathlib.Path(sys.argv[2]),sys.argv[3])",
                        str(Path(__file__).resolve()),
                        str(out),
                        mode,
                    ],
                    pass_fds=(lock.fileno(),),
                )
            )
        codes = [w.wait() for w in workers]
        if any(codes):
            raise SystemExit(
                f"Worker status {dict(zip(modes,codes))}. No test run. Resume from saved epochs."
            )
    finally:
        for w in workers:
            if w.poll() is None:
                w.terminate()
        for w in workers:
            w.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument(
        "--check", action="store_true", help="Read-only check while training continues"
    )
    args = ap.parse_args()
    out = args.run.resolve(strict=True)
    os.environ.update(
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONNOUSERSITE="1"
    )
    # Some shared filesystems require a writable descriptor for exclusive locks.
    with (out / "run.lock").open("rb" if args.check else "r+b") as lock:
        if not args.check:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(
                    "Run still locked. Leave the current trainer running or stop it at an epoch boundary before resuming."
                )
        cfg = config(out)
        r = runner(out)
        done = {k: progress(r, out, cfg, k) for k in ("vit", *ARMS)}
        print(out, cfg["temporal"], "saved epochs", done, flush=True)
        if args.check:
            print("Read-only checkpoint check passed. No training started.")
            return
        if (out / "comparison.csv").is_file():
            print("Comparison already exists. Nothing to train.")
            return
        if not r.torch.cuda.is_available():
            raise SystemExit("Run inside the V100 allocation.")
        if done["vit"] < cfg["vit_epochs"]:
            if any(done[k] for k in ARMS):
                raise ValueError("Spread checkpoints exist before ViT completion")
            launch(out, lock, ["vit"])
        pending = [k for k in ARMS if done[k] < cfg["epochs"]]
        if pending:
            launch(out, lock, pending)
        for k in ("vit", *ARMS):
            if progress(r, out, cfg, k) != limit(cfg, k):
                raise ValueError(f"Incomplete stage {k}")
        # The original fit() skips all completed epochs and loads each best checkpoint.
        print(
            "All epochs saved. Running original validation, selection and test reporting.",
            flush=True,
        )
        cmd = [
            sys.executable,
            "-u",
            str(out / "code/run.py"),
            "--out",
            str(out),
            "--ts",
            "4",
            "--temporal",
            cfg["temporal"],
            "--epochs",
            str(cfg["epochs"]),
            "--vit-epochs",
            str(cfg["vit_epochs"]),
        ]
        for k in ("assets", "clean", "raw"):
            cmd.extend(["--" + k, cfg["paths"][k]])
        subprocess.run(cmd, pass_fds=(lock.fileno(),), check=True)


if __name__ == "__main__":
    main()
