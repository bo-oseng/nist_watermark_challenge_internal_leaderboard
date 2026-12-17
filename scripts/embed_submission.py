"""Embed fixed benchmark topics and build a validated NIST submission folder."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from time import perf_counter
from typing import Callable, Sequence
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from resources import AUTO, add_resource_args, resolve_resources

SCRIPTS_DIR = Path(__file__).resolve().parent
BENCH_ROOT = SCRIPTS_DIR.parent
PAYLOAD_SEED = 2026121101
PAYLOAD_LENGTHS = (0, 64, 256)
MODES = ("all", "main")
CATEGORIES = ("Camera_Capture", "Synthetic")
# Team kit: only the shipped val set (val/) is built in. Other image folders go through --custom_val_dir.
ALT_VAL_DIRS: dict[str, Path] = {}
# Python 3.12+ with PyYAML for the official validator (configs/submission_validator.py).
VALIDATOR_PYTHON_ENV = "NIST_VALIDATOR_PYTHON"
CONFIG_FILES = ("pipeline_config.yaml", "submission_validator.py", "xml_parser.py", "xml_utils.py")
RUN_ATTRIBUTES = ("trainingData", "priority", "trained", "desc", "link", "model")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".avif"}
KIT_INTEGRITY: dict | None = None  # set by main() from scripts/kit_integrity.py (None = not checked)


@dataclass(frozen=True)
class ImageRecord:
    img_idx: int
    category: str


@dataclass(frozen=True)
class Instruction:
    topic_id: str
    image_file: str
    payload_length: int | None
    payload_bits: str | None


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bench_root", type=Path, default=BENCH_ROOT)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--adapter", required=True,
                        help="module:ClassName (e.g. adapters.my_adapter:MyAdapter) "
                             "or path/to/file.py:ClassName (e.g. ~/my_decoder.py:MyDecoder)")
    parser.add_argument("--adapter_kwargs", default="{}", help="JSON object for the custom adapter constructor")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dec_batch", type=positive_int, default=32)
    parser.add_argument(
        "--gpus", type=lambda value: parse_gpus(value), default=None,
        help="nvidia-smi GPU indices, e.g. 0,1,2,3: split images into one shard per GPU (embedding and evaluation). "
             "'auto' picks idle GPUs (see --max_gpus, --gpu_max_mem_mib, --gpu_max_util)",
    )
    add_resource_args(parser)


def add_embed_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tag", help="Run name under <bench_root>/runs")
    parser.add_argument("--out_dir", type=Path, help="Override the run directory")
    val = parser.add_mutually_exclusive_group()
    val.add_argument("--val_set", choices=("nist_bench", *ALT_VAL_DIRS), default="nist_bench")
    val.add_argument("--custom_val_dir", type=Path)
    parser.add_argument("--limit_imgs", type=nonnegative_int, default=0)
    # None = all three. run_bench.py --submission_dir passes an explicit value on to eval as a filter.
    parser.add_argument(
        "--payload_lengths", type=payload_lengths_arg, default=None,
        help="Comma-separated subset of 0,64,256 to embed (default: all three), e.g. 256. "
             "With --submission_dir: evaluate only these lengths of the submission.",
    )
    parser.add_argument("--embed_threads", type=positive_int, default=4,
                        help="Threads per process for PNG decoding and lossless WebP encoding")
    parser.add_argument("--embed_shard", type=lambda value: parse_shard(value), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--staging_run_dir", type=Path, default=None, help=argparse.SUPPRESS)


def payload_lengths_arg(value: str) -> tuple[int, ...]:
    try:
        lengths = tuple(sorted({int(part) for part in value.split(",") if part.strip()}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {value!r}") from exc
    if not lengths or set(lengths) - set(PAYLOAD_LENGTHS):
        raise argparse.ArgumentTypeError(f"payload lengths must be a non-empty subset of {PAYLOAD_LENGTHS}")
    return lengths


def output_dir(args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        return args.out_dir.resolve()
    if not args.tag or Path(args.tag).name != args.tag or args.tag in {".", ".."}:
        raise ValueError("Pass --out_dir or a single directory name in --tag")
    return (args.bench_root / "runs" / args.tag).resolve()


def _import_adapter_file(path: Path):
    """Import a Python file given by path and return the module.

    A file inside this kit's scripts/adapters/ package is imported as adapters.<name>. Any other file is
    loaded as adapters._ext_<name>, so a relative ``from .base import ...`` still finds this kit's
    adapters/base.py. Its folder is appended to sys.path so it can import its own helper modules with
    absolute imports (kit modules win name clashes).
    """
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"--adapter file not found: {path}")
    if path.suffix != ".py":
        raise ValueError(f"--adapter file must be a .py file, got {path}")
    if path.parent == SCRIPTS_DIR / "adapters":
        return importlib.import_module(f"adapters.{path.stem}")
    if str(path.parent) not in sys.path:
        sys.path.append(str(path.parent))
    importlib.import_module("adapters")
    name = "adapters._ext_" + re.sub(r"\W", "_", path.stem)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        del sys.modules[name]
        if getattr(exc, "name", None) and str(exc.name).startswith("adapters."):
            raise ImportError(
                f"{path}: {exc}. A relative import (`from .x import ...`) only finds files in this kit's "
                "scripts/adapters/. Import your own helper modules with absolute imports (`from my_model import Net`)."
            ) from exc
        raise
    return module


def adapter_class(args: argparse.Namespace):
    """Return the adapter class selected by --adapter (without constructing it).

    --adapter forms:
      * module:ClassName            e.g. adapters.my_adapter:MyAdapter (scripts/ and bench_root on sys.path)
      * path/to/file.py:ClassName   e.g. ~/my_decoder.py:MyDecoder (relative to the current directory)
    """
    from adapters.base import BaseWatermarkAdapter

    target, separator, class_name = args.adapter.rpartition(":")
    if not separator or not target or not class_name:
        raise ValueError("--adapter must use module:ClassName or path/to/file.py:ClassName form")
    if target.endswith(".py") or "/" in target or os.sep in target:
        module = _import_adapter_file(Path(target))
    else:
        if str(args.bench_root.resolve()) not in sys.path:
            sys.path.append(str(args.bench_root.resolve()))
        module = importlib.import_module(target)
    found = getattr(module, class_name, None)
    if found is None:
        raise ValueError(f"--adapter {args.adapter}: {target} has no attribute {class_name!r}")
    # By name, so a base imported under a second module path (e.g. scripts.adapters.base) also counts.
    if not (isinstance(found, type) and any(base.__name__ == BaseWatermarkAdapter.__name__ for base in found.__mro__)):
        raise TypeError(f"--adapter {args.adapter}: {class_name} must subclass adapters.base.BaseWatermarkAdapter")
    return found


def adapter_label(args: argparse.Namespace) -> str:
    """Short adapter name for default run directory names (no import)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", args.adapter.rpartition(":")[2]) or "adapter"


def load_adapter(args: argparse.Namespace):
    cls = adapter_class(args)
    kwargs = json.loads(args.adapter_kwargs)
    if not isinstance(kwargs, dict):
        raise ValueError("--adapter_kwargs must be a JSON object")
    parameters = inspect.signature(cls).parameters
    for name in ("device", "dec_batch"):
        param = parameters.get(name)
        if param is not None and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            kwargs.setdefault(name, getattr(args, name))
    return cls(**kwargs)


def read_val_manifest(bench_root: Path) -> dict[str, tuple[ImageRecord, Path]]:
    with (bench_root / "manifests/val_manifest.csv").open(newline="", encoding="utf-8") as fh:
        return {
            row["filename"]: (
                ImageRecord(int(row["img_idx"]), row["category"]),
                bench_root / row["rel_path"],
            )
            for row in csv.DictReader(fh)
        }


def read_instructions(path: Path) -> dict[str, Instruction]:
    topics = {}
    for node in ET.parse(path).getroot().findall("topic"):
        topic_id = (node.findtext("num") or "").strip()
        if not topic_id or topic_id in topics:
            raise ValueError(f"{path}: missing or duplicate topic ID {topic_id!r}")
        payload = node.find("payload")
        length = payload.get("length") if payload is not None else None
        payload_length = int(length) if length else None
        payload_bits = (payload.text or "").strip() if payload is not None else None
        topics[topic_id] = Instruction(
            topic_id, (node.findtext("image") or "").strip(), payload_length, payload_bits,
        )
    if not topics:
        raise ValueError(f"{path}: no topics")
    return topics


def image_category(path: Path) -> str:
    return next((part for part in reversed(path.parent.parts) if part in CATEGORIES), "Unknown")


def discover_images(folder: Path) -> dict[str, tuple[ImageRecord, Path]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Validation directory not found: {folder}")
    paths = sorted(
        (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.relative_to(folder).as_posix(),
    )
    images = {}
    for idx, path in enumerate(paths):
        if path.name in images:
            raise ValueError(f"Duplicate image filename in {folder}: {path.name}")
        images[path.name] = (ImageRecord(idx, image_category(path)), path)
    if not images:
        raise ValueError(f"No supported images in {folder}")
    return images


def write_instructions(images: dict[str, tuple[ImageRecord, Path]], path: Path) -> None:
    root = ET.Element("topics")
    rng = np.random.default_rng(PAYLOAD_SEED)
    for filename, (record, _) in images.items():
        for offset, length in enumerate(PAYLOAD_LENGTHS, start=1):
            topic = ET.SubElement(root, "topic")
            ET.SubElement(topic, "num").text = f"topic_{record.img_idx * len(PAYLOAD_LENGTHS) + offset}"
            ET.SubElement(topic, "num_images_min").text = "1"
            ET.SubElement(topic, "num_images_max").text = "2"
            ET.SubElement(topic, "eval_diversity").text = "F"
            ET.SubElement(topic, "prompt", usage="text-based-generation")
            ET.SubElement(topic, "prompt_id")
            ET.SubElement(topic, "image", usage="post-hoc").text = filename
            payload = ET.SubElement(topic, "payload", type="multi-bit" if length else "zero-bit", length=str(length))
            if length:
                payload.text = "".join(map(str, rng.integers(0, 2, size=length)))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def run_validator(run_dir: Path, bench_root: Path, is_full_topics: bool) -> str:
    validator = run_dir / "configs/submission_validator.py"
    if not validator.is_file():
        validator = bench_root / "configs/submission_validator.py"
    executable = os.environ.get(VALIDATOR_PYTHON_ENV) or sys.executable
    if executable == sys.executable:
        try:
            compile(validator.read_bytes(), str(validator), "exec")
        except SyntaxError:
            if sys.version_info >= (3, 12):
                raise
            # The supplied validator uses Python 3.12 f-string syntax. Keep its source intact.
            # Order: python3.12/3.13/3.14 on PATH, then the conda base python next to this env.
            conda_base = Path(sys.executable).parent / "../../../bin/python"
            candidates = [shutil.which(f"python3.{minor}") for minor in (12, 13, 14)]
            candidates.append(str(conda_base.resolve()) if conda_base.is_file() else None)
            executable = next((path for path in candidates if path), None)
            if executable is None:
                raise RuntimeError(
                    "The official submission validator (configs/submission_validator.py) needs Python 3.12+ "
                    f"with PyYAML. Set {VALIDATOR_PYTHON_ENV}=/path/to/python3.12 (see 사용법.md 2.3). "
                    "Embedding always runs the validator: --skip_validator exists only for evaluation (debug only)."
                )

    command = [executable, "-B", str(validator), "--topics", "inputs/instructions.xml"]
    if not is_full_topics:
        command.append("--format_only")
    try:
        result = subprocess.run(command, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except OSError as exc:
        raise RuntimeError(f"Cannot run the official validator with {executable}: {exc}. "
                           f"Set {VALIDATOR_PYTHON_ENV} to a Python 3.12+ with PyYAML (see 사용법.md 2.3). Embedding "
                           "always runs the validator: --skip_validator exists only for evaluation (debug only).") from exc
    output = result.stdout.strip()
    if result.returncode:
        hint = ""
        if "No module named 'yaml'" in output:
            hint = f"\nHint: install PyYAML for {executable} (`{executable} -m pip install pyyaml`)."
        raise RuntimeError(f"Official validator failed (exit {result.returncode}, python {executable}) "
                           f"in {run_dir}\n{output}{hint}")
    print(output, flush=True)
    return output


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")



# ---------------------------------------------------------------- multi-GPU sharding helpers
def parse_gpus(value: str):
    """'0,1,2' -> ('0', '1', '2'); 'auto' -> AUTO (resolved later by resources.resolve_resources)."""
    if value.strip().lower() == AUTO:
        return AUTO
    gpus = tuple(part.strip() for part in value.split(",") if part.strip())
    if not gpus or any(not gpu.isdigit() for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError(f"--gpus expects distinct nvidia-smi indices such as 0,1,2,3, got {value!r}")
    return gpus


def parse_shard(value: str) -> tuple[int, int]:
    try:
        index, total = (int(part) for part in value.split("/"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected K/N, got {value!r}") from exc
    if total < 1 or not 0 <= index < total:
        raise argparse.ArgumentTypeError(f"expected 0 <= K < N, got {value!r}")
    return index, total


def strip_option(argv: list[str], name: str) -> list[str]:
    """Remove `name VALUE` and `name=VALUE` from an argv list."""
    out, skip = [], False
    for token in argv:
        if skip:
            skip = False
        elif token == name:
            skip = True
        elif not token.startswith(name + "="):
            out.append(token)
    return out


def _log_tail(path: Path, lines: int = 25) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def run_on_gpus(script: Path, argv: list[str], gpus: Sequence[str],
                shard_args: Callable[[int, int], list[str]], log_dir: Path, label: str,
                final_log_dir: Path | None = None) -> None:
    """Run `script argv` once per GPU (one shard each) and wait for all of them.

    final_log_dir: where the logs end up when log_dir is inside a temporary staging folder (embedding);
    that path is the one printed.

    nvidia-smi indices are pinned with CUDA_DEVICE_ORDER=PCI_BUS_ID, so --gpus 3 really is nvidia-smi GPU 3.
    One failing shard stops the others and raises with the tail of its log.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    base = strip_option(list(argv), "--gpus")
    procs = []

    def stop_all() -> None:
        for _, _, proc, log, _ in procs:
            if proc.poll() is None:
                proc.terminate()
        for _, _, proc, log, _ in procs:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()

    def on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, on_signal)
    try:
        for index, gpu in enumerate(gpus):
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu}
            log_path = log_dir / f"{label}_shard{index}_gpu{gpu}.log"
            log = log_path.open("w", encoding="utf-8")
            command = [sys.executable, "-B", str(script), *base, *shard_args(index, len(gpus))]
            proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            procs.append((index, gpu, proc, log, log_path))
        if final_log_dir is None:
            print(f"[{label}] {len(gpus)} shards on GPUs {','.join(gpus)}; logs: {log_dir}", flush=True)
        else:
            print(f"[{label}] {len(gpus)} shards on GPUs {','.join(gpus)}; logs: {final_log_dir} "
                  "(written there when this step finishes; on a failure the log tail is printed here)", flush=True)
        pending = list(procs)
        while pending:
            for item in list(pending):
                index, gpu, proc, log, log_path = item
                code = proc.poll()
                if code is None:
                    continue
                pending.remove(item)
                if code:
                    raise RuntimeError(f"[{label}] shard {index} on GPU {gpu} failed (exit {code}):\n{_log_tail(log_path)}")
                print(f"[{label}] shard {index} on GPU {gpu} finished", flush=True)
            time.sleep(2)
    finally:
        stop_all()
        signal.signal(signal.SIGTERM, previous)


def image_pixels(path: Path) -> int:
    with Image.open(path) as image:  # reads the header only
        return image.width * image.height


def balanced_shard(items: list, weights: list[int], index: int, total: int) -> list:
    """Items of shard `index` out of `total`, balanced by weight (largest first to the least-loaded shard).

    Deterministic: ties go to the lower position / lower shard, so every process computes the same split.
    Each shard keeps the original item order. Outputs never depend on the split, only run time does.
    """
    loads, owner = [0] * total, [0] * len(items)
    for position in sorted(range(len(items)), key=lambda i: (-weights[i], i)):
        shard = min(range(total), key=lambda s: (loads[s], s))
        owner[position] = shard
        loads[shard] += weights[position]
    return [item for position, item in enumerate(items) if owner[position] == index]


# ---------------------------------------------------------------- embedding
def load_clean(path: Path) -> tuple[np.ndarray, bytes | None]:
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB")), source.info.get("exif")


def watermarked_name(topic: Instruction, clean_file: str) -> str:
    if not re.fullmatch(r"topic_\d+", topic.topic_id):
        raise ValueError(f"Invalid topic ID for submission filename: {topic.topic_id}")
    return f"{topic.topic_id}.image{Path(clean_file).stem}.1.watermarked.webp"


def embed_topic(adapter, topic: Instruction, image: np.ndarray) -> tuple[np.ndarray, float]:
    length, bits = topic.payload_length, topic.payload_bits
    if length not in PAYLOAD_LENGTHS or bits is None or len(bits) != length or set(bits) - {"0", "1"}:
        raise ValueError(f"Invalid instructions payload for {topic.topic_id}")
    start = perf_counter()
    marked = adapter.embed_image(image.copy(), length, bits)
    elapsed = perf_counter() - start
    if not isinstance(marked, np.ndarray) or marked.dtype != np.uint8 or marked.shape != image.shape:
        raise ValueError(f"{topic.topic_id}: embed_image must return uint8 RGB at shape {image.shape}")
    return marked, elapsed


def save_webp(marked: np.ndarray, exif: bytes | None, output: Path) -> None:
    metadata = {"exif": exif} if exif else {}
    Image.fromarray(marked).save(output, format="WEBP", lossless=True, quality=100, **metadata)


EmbedJob = tuple[str, Path, list[Instruction]]  # (clean filename, clean path, topics to embed)


def build_jobs(selected: list[str], images: dict, instructions: dict[str, Instruction],
               lengths: tuple[int, ...]) -> list[EmbedJob]:
    by_image = {name: [] for name in selected}
    for topic in instructions.values():
        if topic.image_file in by_image:
            by_image[topic.image_file].append(topic)
    jobs = []
    for filename in selected:
        topics = by_image[filename]
        if sorted(topic.payload_length for topic in topics) != list(PAYLOAD_LENGTHS):
            raise ValueError(f"Expected one topic per payload length for {filename}")
        wanted = [topic for topic in topics if topic.payload_length in lengths]
        jobs.append((filename, images[filename][1].resolve(strict=True), wanted))
    return jobs


def embed_images(adapter, jobs: list[EmbedJob], run_dir: Path, threads: int) -> dict[str, float]:
    """Embed every topic of `jobs`; return {topic_id: embed seconds}.

    The model runs on this thread. PNG decoding (prefetched) and lossless WebP encoding run on a
    thread pool, so GPU work and CPU I/O overlap. At most 2*threads images are held in memory.
    """
    elapsed: dict[str, float] = {}
    window = max(2, 2 * threads)
    out_dir = run_dir / "datasets/watermarked"
    with ThreadPoolExecutor(max_workers=threads) as pool:
        loads = {}

        def prefetch(index: int) -> None:
            if index < len(jobs) and index not in loads:
                loads[index] = pool.submit(load_clean, jobs[index][1])

        for index in range(window):
            prefetch(index)
        saves = deque()
        for index, (filename, _, topics) in enumerate(jobs):
            image, exif = loads.pop(index).result()
            prefetch(index + window)
            for topic in topics:
                marked, seconds = embed_topic(adapter, topic, image)
                elapsed[topic.topic_id] = seconds
                saves.append(pool.submit(save_webp, marked, exif, out_dir / watermarked_name(topic, filename)))
            while len(saves) > window:
                saves.popleft().result()
            if (index + 1) % 10 == 0 or index + 1 == len(jobs):
                print(f"Embedded {index + 1}/{len(jobs)} images", flush=True)
        while saves:
            saves.popleft().result()
    return elapsed


def embed(args: argparse.Namespace) -> Path:
    start = perf_counter()
    bench_root = args.bench_root.resolve()
    mode = args.mode or "main"
    val_set = "custom" if args.custom_val_dir else args.val_set
    worker = args.embed_shard is not None
    if worker:
        if args.staging_run_dir is None:
            raise ValueError("--embed_shard needs --staging_run_dir")
        destination = None
    else:
        destination = output_dir(args)
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError(f"Run directory is not empty: {destination}. Use a new run or --reuse_embedded.")
    if val_set == "nist_bench":
        images = read_val_manifest(bench_root)
    else:
        folder = args.custom_val_dir.resolve() if args.custom_val_dir else ALT_VAL_DIRS[val_set]
        images = discover_images(folder)

    selected = sorted(images, key=lambda filename: images[filename][0].img_idx)
    lengths = tuple(args.payload_lengths or PAYLOAD_LENGTHS)
    if args.limit_imgs:
        selected = selected[:args.limit_imgs]
    if not selected:
        raise ValueError("No images selected for embedding")

    if worker:  # one GPU shard: embed every N-th image into the parent's staging folder
        index, total = args.embed_shard
        run_dir = args.staging_run_dir.resolve(strict=True)
        instructions = read_instructions(run_dir / "inputs/instructions.xml")
        mine = balanced_shard(selected, [image_pixels(images[name][1]) for name in selected], index, total)
        jobs = build_jobs(mine, images, instructions, lengths)
        adapter = load_adapter(args)
        elapsed = embed_images(adapter, jobs, run_dir, args.embed_threads)
        parts = run_dir / ".embed_parts"
        parts.mkdir(exist_ok=True)
        write_json(parts / f"part_{index}.json", {"metadata": adapter.metadata(), "elapsed": elapsed})
        print(f"Embed shard {index}/{total}: {len(elapsed)} topics", flush=True)
        return run_dir

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-embed-", dir=destination.parent) as staging:
        run_dir = Path(staging) / destination.name
        for relative in ("configs", "datasets/watermarked", "datasets/unwatermarked", "inputs", "outputs"):
            (run_dir / relative).mkdir(parents=True)
        for name in CONFIG_FILES:
            shutil.copy2(bench_root / "configs" / name, run_dir / "configs" / name)

        instructions_path = run_dir / "inputs/instructions.xml"
        if val_set == "nist_bench":
            instructions_path.symlink_to(bench_root / "inputs/instructions.xml")
        else:
            write_instructions(images, instructions_path)
        instructions = read_instructions(instructions_path)
        jobs = build_jobs(selected, images, instructions, lengths)
        for filename, clean, _ in jobs:
            (run_dir / "datasets/unwatermarked" / filename).symlink_to(clean)

        gpus = list(args.gpus or ())[:len(jobs)]
        if gpus:
            run_on_gpus(
                Path(__file__).resolve(), sys.argv[1:], gpus,
                lambda index, total: ["--embed_shard", f"{index}/{total}", "--staging_run_dir", str(run_dir)],
                run_dir / "logs", "embed", final_log_dir=destination / "logs",
            )
            parts_dir = run_dir / ".embed_parts"
            parts = [json.loads((parts_dir / f"part_{index}.json").read_text(encoding="utf-8")) for index in range(len(gpus))]
            adapter_metadata = parts[0]["metadata"]
            if any(part["metadata"] != adapter_metadata for part in parts):
                raise ValueError("Embed shards report different adapter metadata")
            elapsed = {topic: seconds for part in parts for topic, seconds in part["elapsed"].items()}
            shutil.rmtree(parts_dir)
        else:
            adapter = load_adapter(args)
            adapter_metadata = adapter.metadata()
            elapsed = embed_images(adapter, jobs, run_dir, args.embed_threads)
        expected = [topic for _, _, topics in jobs for topic in topics]
        if set(elapsed) != {topic.topic_id for topic in expected}:
            raise ValueError("Embedded topics do not match the selected topics")

        xml_root = ET.Element("EmbedderResults", teamName=str(adapter_metadata["teamName"]))
        xml_run = ET.SubElement(xml_root, "EmbedderRunResult", {
            key: str(adapter_metadata[key]) for key in RUN_ATTRIBUTES
        })
        for filename, _, topics in jobs:
            for topic in topics:
                xml_topic = ET.SubElement(xml_run, "EmbedderTopicResult", {
                    "topic": topic.topic_id, "elapsedTimeSec": f"{elapsed[topic.topic_id]:.6f}",
                    "approach": "post-hoc", "eval_diversity": "F", "prompt": "",
                })
                ET.SubElement(xml_topic, "Image", {
                    "filename": watermarked_name(topic, filename), "approach": "post-hoc",
                    "payloadType": "multi-bit" if topic.payload_length else "zero-bit",
                    "payloadLength": str(topic.payload_length), "payloadValue": topic.payload_bits or "0",
                    "comment": "", "filename_unwatermarked": filename,
                })

        ET.indent(xml_root)
        xml = ET.tostring(xml_root, encoding="unicode")
        (run_dir / "inputs/submission.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE EmbedderResults SYSTEM "EmbedderResult.dtd">\n' + xml + "\n",
            encoding="utf-8",
        )
        is_full_topics = len(xml_run) == len(instructions)
        validator_output = run_validator(run_dir, bench_root, is_full_topics)
        write_json(run_dir / "embed_manifest.json", {
            "tag": args.tag or destination.name,
            "val_set": val_set,
            "mode": mode,
            "payload_lengths": list(lengths),
            "gpus": gpus or None,
            "images": {name: asdict(record) for name, (record, _) in images.items()},
            "is_full_topics": is_full_topics,
            "adapter_metadata": adapter_metadata,
            "validator_output": validator_output,
            "elapsed_embed_sec": perf_counter() - start,
            # Team kit integrity of the embedding stage (warn only); eval merges it into meta.json.
            "kit_integrity": KIT_INTEGRITY,
            "comparable": None if KIT_INTEGRITY is None else bool(KIT_INTEGRITY.get("comparable")),
        })
        run_dir.rename(destination)
    print(f"Embedded {len(xml_run)} topics across {len(jobs)} images in {destination}", flush=True)
    if (destination / "logs").is_dir():
        print(f"Embed logs: {destination / 'logs'}", flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_shared_args(parser)
    add_embed_args(parser)
    args = parser.parse_args()
    if not args.tag and args.out_dir is None and args.embed_shard is None:
        parser.error("pass --tag or --out_dir")
    try:
        if not adapter_class(args).can_embed():
            parser.error(
                "this adapter is decoder-only (no embed_image). Embed with your own code into a NIST "
                "submission folder and evaluate it with eval_submission.py / run_bench.py --submission_dir DIR"
            )
        resolve_resources(args, workers=False)
    except (ValueError, RuntimeError, TypeError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.embed_shard is None:  # once, in the parent process; warns only, never stops the run
        global KIT_INTEGRITY
        import kit_integrity

        KIT_INTEGRITY = kit_integrity.check(args, "embed")
    embed(args)


if __name__ == "__main__":
    main()
