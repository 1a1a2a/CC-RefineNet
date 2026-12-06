#!/usr/bin/env python3
"""Fill idle GPUs with unfinished approved baseline runs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from run_all15 import ALL_15_CATEGORIES, PROJECT_ROOT
from cc_refinenet.config import DEFAULT_CONFIG_PATH, load_config


OPTIONS = {
    "prnet": ("--augmentation", "mvtec-only"),
    "supersimplenet": ("--preset", "sensum-supervised-256"),
    "bgad": ("--score-reference", "bank_fit"),
    "segdecnet": ("--preset", "ksdd2-fully-supervised"),
}
ENTRY_METHODS = {str(PROJECT_ROOT / "scripts" / f"run_baseline_{name}.py"): name for name in OPTIONS}
Job = tuple[str, str]


def log(message: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


def running_jobs() -> set[tuple[int, Job]]:
    active = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if len(argv) < 2 or "--category" not in argv:
                continue
            script = Path(next((arg for arg in argv[1:] if not arg.startswith("-")), ""))
            if not script.is_absolute():
                if not (proc / "cwd").readlink().is_relative_to(PROJECT_ROOT):
                    continue
                script = PROJECT_ROOT / script
            method = ENTRY_METHODS.get(str(script))
            if method is None:
                continue
            category = argv[argv.index("--category") + 1]
            environment = (proc / "environ").read_bytes().split(b"\0")
            selector = next((item.partition(b"=")[2] for item in environment if item.startswith(b"CUDA_VISIBLE_DEVICES=")), b"")
            if selector.isdigit():
                active.add((int(selector), (method, category)))
        except OSError:
            continue
    return active


def gpu_memory() -> dict[int, int]:
    csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    return {int(index): int(memory) for index, memory in (line.split(",") for line in csv.splitlines())}


def free_host_memory() -> int:
    with Path("/proc/meminfo").open() as handle:
        value = next(line for line in handle if line.startswith("MemAvailable:"))
    return int(value.split()[1]) // 1024


def launch(job: Job, gpu: int, output: Path, config: Path) -> tuple[subprocess.Popen, int, Path, int]:
    method, category = job
    logs = output / f"baseline_{method}" / "_launcher_logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / f"queue_gpu{gpu}_{category}.log"
    with path.open("a", encoding="utf-8") as handle:
        offset = handle.tell()
        process = subprocess.Popen(
            [sys.executable, f"scripts/run_baseline_{method}.py", "--config", str(config),
             "--category", category, "--device", "cuda:0", *OPTIONS[method]],
            cwd=PROJECT_ROOT,
            env={
                **os.environ,
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    log(f"START gpu={gpu} pid={process.pid} {method}/{category} log={path}")
    return process, gpu, path, offset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--methods", choices=tuple(OPTIONS), nargs="+", default=tuple(OPTIONS))
    parser.add_argument("--bgad-pair-gpu", type=int, help="GPU with capacity for a second BGAD run")
    args = parser.parse_args()
    if args.bgad_pair_gpu is not None and args.bgad_pair_gpu not in args.gpus:
        parser.error("--bgad-pair-gpu must be included in --gpus")
    output = Path(load_config(args.config)["paths"]["output_dir"])
    directories = {(method, category): output / f"baseline_{method}" / category / "fold0_seed42"
                   for method in args.methods for category in ALL_15_CATEGORIES}
    category_order = {category: index for index, category in enumerate(ALL_15_CATEGORIES)}
    children = {}
    retries = Counter()
    failed = set()
    available_since = {}
    last_status = None

    while True:
        for job, (child, gpu, path, offset) in tuple(children.items()):
            code = child.poll()
            if code is None:
                continue
            del children[job]
            if code == 0 and (directories[job] / "result.json").is_file():
                log(f"DONE gpu={gpu} {'/'.join(job)}")
                continue
            with path.open(encoding="utf-8", errors="replace") as handle:
                handle.seek(offset)
                errors = handle.read()
            if retries[job] == 0 and ("CUDA out of memory" in errors or "torch.OutOfMemoryError" in errors):
                retries[job] += 1
                log(f"RETRY gpu={gpu} {'/'.join(job)} from existing checkpoint after CUDA OOM")
                continue
            failed.add(job)
            log(f"FAILED gpu={gpu} {'/'.join(job)} exit={code} log={path}")

        pending = [job for job, directory in directories.items() if not (directory / "result.json").is_file()]
        if not pending and not children:
            log(f"All {len(directories)} baseline category results are on disk")
            return

        active = running_jobs() | {(gpu, job) for job, (_, gpu, _, _) in children.items()}
        status = (len(pending), tuple(sorted(active)))
        if status != last_status:
            log(f"REMAINING={len(pending)} ACTIVE=" + ", ".join(f"{gpu}:{'/'.join(job)}" for gpu, job in sorted(active)))
            last_status = status
        claimed = {job for _, job in active} | failed
        try:
            memory = gpu_memory()
        except (OSError, subprocess.SubprocessError) as error:
            log(f"Waiting for GPU status: {error}")
            time.sleep(20)
            continue
        now = time.monotonic()
        devices = sorted(args.gpus, key=lambda gpu: (gpu == args.bgad_pair_gpu and any(device == gpu for device, _ in active)))
        for gpu in devices:
            if gpu not in memory:
                continue
            on_gpu = [job for device, job in active if device == gpu]
            options = [job for job in pending if job not in claimed]
            exclusive = not on_gpu and memory[gpu] < 128
            bgad_pair = (gpu == args.bgad_pair_gpu and len(on_gpu) == 1 and on_gpu[0][0] == "bgad"
                         and memory[gpu] < 6000 and free_host_memory() >= 5000)
            if not exclusive and not bgad_pair:
                available_since.pop(gpu, None)
                continue
            if bgad_pair:
                options = [job for job in options if job[0] == "bgad"]
            current_jobs = tuple(on_gpu)
            previous_jobs, since = available_since.setdefault(gpu, (current_jobs, now))
            if previous_jobs != current_jobs:
                available_since[gpu] = (current_jobs, now)
                continue
            if not options or now - since < 40:
                continue
            backlog = Counter(method for method, _ in pending)
            workers = Counter(method for _, (method, _) in active)
            job = max(options, key=lambda item: (
                (directories[item] / "weights" / "checkpoint.pt").is_file(),
                backlog[item[0]] / (workers[item[0]] + 1),
                category_order[item[1]] if bgad_pair else -category_order[item[1]],
            ))
            children[job] = launch(job, gpu, output, args.config.resolve())
            active.add((gpu, job))
            claimed.add(job)
            available_since.pop(gpu, None)

        if pending and not active and all(job in failed for job in pending):
            raise RuntimeError(f"Check launcher logs for {', '.join('/'.join(job) for job in pending)}")
        time.sleep(20)


if __name__ == "__main__":
    main()
