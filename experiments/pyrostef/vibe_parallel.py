"""One experiment lock, separate Python/CUDA process and log for each seed."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def queue(v, jobs, lock):
    pending = []
    for seed in v.SEEDS:
        result = v.OUT / f"seed{seed}" / "result.json"
        if result.exists():
            obj = v.read(result)
            v.require(
                obj["seed"] == seed
                and obj["config"] == v.sha(v.OUT / "config.json")
                and "test" in obj,
                result,
            )
            print("Already complete", seed)
        else:
            pending.append(seed)
    running = {}
    failed = []
    try:
        while pending or running:
            while pending and len(running) < jobs and not failed:
                seed = pending.pop(0)
                file = v.OUT / f"seed{seed}.log"
                with file.open("a") as stream:
                    print(
                        "\nStart", time.ctime(), "seed", seed, file=stream, flush=True
                    )
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(Path(__file__).resolve()),
                            "--worker",
                            str(seed),
                            "--fd",
                            str(lock.fileno()),
                        ],
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        pass_fds=(lock.fileno(),),
                    )
                running[seed] = proc
                print("Starting", seed, proc.pid, file, flush=True)
            if not running:
                break
            time.sleep(2)
            for seed, proc in list(running.items()):
                status = proc.poll()
                if status is None:
                    continue
                del running[seed]
                if status or not (v.OUT / f"seed{seed}" / "result.json").is_file():
                    failed.append(seed)
                    print(
                        "Failed",
                        seed,
                        "exit",
                        status,
                        "check",
                        v.OUT / f"seed{seed}.log",
                        "Pausing new launches.",
                        flush=True,
                    )
                else:
                    print("Finished", seed, flush=True)
    finally:
        for proc in running.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in running.values():
            proc.wait()
    v.report()
    if failed:
        raise SystemExit(
            f"Failed seeds {failed}. Queued {pending}. Rerun after resolving the error."
        )


def main():
    import vibe as v

    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", type=int, choices=range(1, 6), nargs="?", default=2)
    parser.add_argument("--worker", type=int, choices=v.SEEDS, help=argparse.SUPPRESS)
    parser.add_argument("--fd", type=int, help=argparse.SUPPRESS)
    opt = parser.parse_args()
    v.OUT.mkdir(exist_ok=True, parents=True)
    path = v.OUT / "lock"
    if opt.worker is not None:
        v.require(
            opt.fd is not None and os.path.samestat(os.fstat(opt.fd), path.stat()),
            "Missing shared launcher lock",
        )
        fcntl.flock(opt.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        v.setup()
        v.train(opt.worker, "cuda")
        return
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "Another ViBE-Net job is active. Stop the sequential launcher first. Do not remove the lock file."
            )
        v.setup()
        if not (v.OUT / "ready.json").exists():
            v.prepare()
        v.require(
            v.read(v.OUT / "ready.json")
            == dict(
                stats=v.sha(v.OUT / "stats.npy"), config=v.sha(v.OUT / "config.json")
            ),
            "Recheck cache",
        )
        v.require(v.torch.cuda.is_available(), "CUDA allocation required")
        print("GPU", v.torch.cuda.get_device_name(), "concurrent seeds", opt.jobs)
        if not (v.OUT / "smoke/result.json").exists():
            v.train(7, "cuda", True)
            v.Samples.frame.cache_clear()
            v.torch.cuda.empty_cache()
        queue(v, opt.jobs, lock)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
