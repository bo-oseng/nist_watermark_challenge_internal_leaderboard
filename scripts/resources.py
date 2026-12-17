"""Automatic GPU and CPU-thread selection for the bench scripts (--gpus auto, --workers auto).

손으로 값을 고르는 방법 (auto 대신 직접 넣을 때):
  * --gpus: `nvidia-smi`를 보고 Memory-Usage가 거의 0이고 GPU-Util이 0~몇 %인 GPU 번호를 쉼표로 적는다.
    예: `--gpus 1,2`. 번호는 nvidia-smi 번호 그대로다 (코드가 CUDA_DEVICE_ORDER=PCI_BUS_ID를 건다).
    다른 사람의 학습이 돌고 있는 GPU는 넣지 않는다. GPU 하나당 프로세스(샤드) 하나가 뜬다.
  * --workers: GPU 프로세스 하나가 공격 변환에 쓰는 CPU 스레드 수다.
    대략 (CPU 스레드 수 - 2) / GPU 수. `nproc`로 CPU 스레드 수를 본다.
    예: 64스레드 서버에서 GPU 4장이면 --workers 15. 서버를 같이 쓰면 더 낮춘다.
    너무 크면 CPU가 넘쳐 오히려 느려지고, 너무 작으면 GPU가 공격 변환을 기다린다.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from typing import Sequence

AUTO = "auto"


def add_resource_args(parser: argparse.ArgumentParser) -> None:
    """Thresholds for --gpus auto. --gpus itself lives in embed_submission.add_shared_args."""
    group = parser.add_argument_group("automatic resources (--gpus auto / --workers auto)")
    # --gpus auto 기준: 이 값 이하로 쓰고 있는 GPU만 "비어 있음"으로 본다.
    group.add_argument("--max_gpus", type=int, default=0,
                       help="--gpus auto: use at most this many idle GPUs (0 = all idle GPUs)")
    # 다른 사람이 잠깐 쉬고 있는 학습 GPU처럼 비어 보여도 쓰면 안 되는 GPU 번호를 적는다. 예: --exclude_gpus 4
    group.add_argument("--exclude_gpus", default="",
                       help="--gpus auto: nvidia-smi indices never to pick, e.g. 4 or 4,5")
    group.add_argument("--gpu_max_mem_mib", type=int, default=1024,
                       help="--gpus auto: a GPU counts as idle when its used memory is at most this (MiB)")
    group.add_argument("--gpu_max_util", type=int, default=10,
                       help="--gpus auto: a GPU counts as idle when its utilization is at most this (%%)")
    group.add_argument("--cpu_reserve", type=int, default=2,
                       help="--workers auto: CPU threads kept free for the main threads and the system")


def _query_gpus() -> list[dict] | None:
    """One nvidia-smi sample per GPU, or None when nvidia-smi is missing or fails."""
    if shutil.which("nvidia-smi") is None:
        return None
    command = [
        "nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        index, name, used, total, util = parts

        def number(text: str) -> float:
            try:
                return float(text)
            except ValueError:  # "[N/A]" on some boards
                return 0.0

        gpus.append({"index": index, "name": name, "mem_used": number(used),
                     "mem_total": number(total), "util": number(util)})
    return gpus


def pick_idle_gpus(max_gpus: int = 0, max_mem_mib: int = 1024, max_util: int = 10,
                   exclude: Sequence[str] = (), samples: int = 3, interval: float = 0.5) -> list[str] | None:
    """Return nvidia-smi indices of idle GPUs, and print why each other GPU was skipped.

    Takes `samples` readings `interval` s apart and keeps the worst memory and utilization of each GPU,
    so a GPU that is idle for a moment between two training steps is not picked.
    Returns None when there is no NVIDIA GPU (no nvidia-smi). Raises when GPUs exist but none is idle.
    """
    worst: dict[str, dict] = {}
    for sample in range(max(1, samples)):
        readings = _query_gpus()
        if readings is None:
            print("[auto] --gpus auto: nvidia-smi not found or failed; running one process on --device", flush=True)
            return None
        for gpu in readings:
            seen = worst.setdefault(gpu["index"], dict(gpu))
            seen["mem_used"] = max(seen["mem_used"], gpu["mem_used"])
            seen["util"] = max(seen["util"], gpu["util"])
        if sample + 1 < samples:
            time.sleep(interval)

    chosen, lines = [], []
    for index in sorted(worst, key=int):
        gpu = worst[index]
        state = f"GPU {index} ({gpu['name']}): {gpu['mem_used']:.0f}/{gpu['mem_total']:.0f} MiB, {gpu['util']:.0f}% util"
        reasons = []
        if index in exclude:
            lines.append(f"  skip {state} -> listed in --exclude_gpus")
            continue
        if gpu["mem_used"] > max_mem_mib:
            reasons.append(f"memory {gpu['mem_used']:.0f} MiB > {max_mem_mib} MiB")
        if gpu["util"] > max_util:
            reasons.append(f"utilization {gpu['util']:.0f}% > {max_util}%")
        if reasons:
            lines.append(f"  skip {state} -> busy: {', '.join(reasons)}")
        elif max_gpus and len(chosen) >= max_gpus:
            lines.append(f"  skip {state} -> idle, but --max_gpus {max_gpus} reached")
        else:
            chosen.append(index)
            lines.append(f"  use  {state}")
    print(f"[auto] --gpus auto (idle = memory <= {max_mem_mib} MiB and utilization <= {max_util}%, "
          f"worst of {samples} samples):", flush=True)
    print("\n".join(lines), flush=True)
    if not chosen:
        raise RuntimeError(
            "--gpus auto found no idle GPU. Wait, pass --gpus explicitly, or raise "
            "--gpu_max_mem_mib / --gpu_max_util."
        )
    print(f"[auto] chosen GPUs: {','.join(chosen)}", flush=True)
    return chosen


def available_cpu_threads() -> int:
    """CPU threads this process may run on (respects taskset / cgroup CPU sets)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS / Windows
        return os.cpu_count() or 1


def auto_workers(n_processes: int, reserve: int = 2) -> int:
    """(available CPU threads - reserve) // GPU processes, at least 1. Prints the result."""
    threads = available_cpu_threads()
    processes = max(1, n_processes)
    workers = max(1, (threads - max(0, reserve)) // processes)
    load = ""
    if hasattr(os, "getloadavg"):
        load = f"; current 1-min load average {os.getloadavg()[0]:.1f}"
    print(f"[auto] --workers auto: ({threads} CPU threads - {reserve} reserved) // {processes} "
          f"process(es) = {workers} attack threads per process{load}", flush=True)
    return workers


def resolve_resources(args: argparse.Namespace, workers: bool = True) -> None:
    """Replace --gpus auto and --workers auto in `args` with concrete values (in place).

    Explicit values pass through unchanged. Call once in the parent process; child processes
    get the concrete values on their command lines.
    """
    if getattr(args, "gpus", None) == AUTO:
        if getattr(args, "shard", None) is not None or getattr(args, "embed_shard", None) is not None:
            raise ValueError("--gpus auto is resolved by the parent process, not by a shard")
        exclude = tuple(part.strip() for part in str(args.exclude_gpus or "").split(",") if part.strip())
        args.gpus = pick_idle_gpus(args.max_gpus, args.gpu_max_mem_mib, args.gpu_max_util, exclude)
        if args.gpus is not None:
            args.gpus = tuple(args.gpus)
    if workers and getattr(args, "workers", None) == AUTO:
        args.workers = auto_workers(len(args.gpus or ()) or 1, args.cpu_reserve)


def parse_workers(value: str):
    """argparse type for --workers: a positive integer or 'auto'."""
    if value.strip().lower() == AUTO:
        return AUTO
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer or 'auto'")
    return number


def gpu_list(gpus: Sequence[str] | None) -> str:
    return ",".join(gpus or ())
