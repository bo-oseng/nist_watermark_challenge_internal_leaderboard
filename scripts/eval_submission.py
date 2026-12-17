"""Evaluate a NIST submission with deterministic attacks and a decoder adapter.

Two ways to name the submission:
  * --run_dir DIR         a run folder made by embed_submission.py (outputs are written into it).
  * --submission_dir DIR  any NIST submission folder (datasets/watermarked/*.webp + inputs/submission.xml,
                          optionally inputs/instructions.xml), e.g. made by a teammate's own embedding code.
                          The folder is only read. A new run folder (--out_dir, or runs/<--tag>, or
                          runs/<submission name>__<adapter class>) links to its WebPs and holds the outputs.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
from importlib.metadata import PackageNotFoundError, version
from itertools import count, repeat
import json
import math
from numbers import Real
import os
from pathlib import Path
import io
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from embed_submission import (
    ALT_VAL_DIRS, BENCH_ROOT, CATEGORIES, CONFIG_FILES, MODES, RUN_ATTRIBUTES, ImageRecord, Instruction,
    adapter_label, add_shared_args, balanced_shard, discover_images, image_category, image_pixels, load_adapter,
    nonnegative_int, parse_shard, payload_lengths_arg, read_instructions, read_val_manifest, run_on_gpus,
    run_validator, strip_option, write_instructions, write_json,
)
from resources import parse_workers, resolve_resources
import kit_integrity

KIT_INTEGRITY: dict | None = None  # set by main() (parent process only); None = not checked

sys.path.insert(0, str(BENCH_ROOT))
from nist_attacks import SPEC_SEED, SPEC_VERSION, Setting, get_settings

RESULT_COLUMNS = (
    "Filepath", "Extracted Payload", "Watermark Detection Score", "Payload Extraction Score",
)
ATTACK_COLUMNS = (
    "setting_key", "group", "cat", "attack_id", "attack_name", "level", "desc",
    "is_watermarked", "topic_id", "img_idx", "category", "payload_length", "gt_payload",
    *RESULT_COLUMNS,
)
FIDELITY_METRICS = ("psnr", "ssim", "lpips", "r_lpips")


@dataclass(frozen=True)
class SubmissionImage:
    topic_id: str
    image_file: str
    clean_file: str
    payload_length: int
    payload_bits: str


EXTERNAL_SOURCE = "external_submission"  # embed_manifest.json "source" of a --submission_dir run


def add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--limit_settings", type=nonnegative_int, default=0)
    # --workers: GPU 프로세스 하나당 공격 변환 CPU 스레드 수. auto = (CPU 스레드 - 예비) / GPU 프로세스 수.
    parser.add_argument("--workers", type=parse_workers, default=8,
                        help="CPU attack threads per process, or 'auto' = (CPU threads - --cpu_reserve) // GPU processes")
    parser.add_argument("--lookahead", type=nonnegative_int, default=1,
                        help="Batches attacked ahead of the one being decoded (memory: about 1+lookahead batches)")
    parser.add_argument("--skip_fidelity", action="store_true")
    parser.add_argument("--skip_validator", action="store_true")
    parser.add_argument("--skip_score", action="store_true")
    parser.add_argument("--shard", type=parse_shard, default=None, help=argparse.SUPPRESS)


def add_submission_args(parser) -> None:
    parser.add_argument(
        "--submission_dir", type=Path,
        help="Evaluate an external NIST submission folder (datasets/watermarked/*.webp + inputs/submission.xml). "
             "The folder is read only; outputs go to --out_dir, runs/<--tag> or runs/<folder>__<adapter>.",
    )


def read_submission(path: Path, instructions: dict[str, Instruction],
                    gt_from_instructions: bool = False) -> list[SubmissionImage]:
    """Parse submission.xml and check every image's payload against instructions.xml.

    gt_from_instructions=True (external --submission_dir runs): the returned ground truth comes ONLY from
    `instructions`; submission.xml values are only compared. Every mismatch is listed in one error.
    """
    def filename(value: str) -> str:
        relative = Path(value)
        if not value or relative == Path(".") or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{path}: expected a dataset-relative image filename, got {value!r}")
        return relative.as_posix()

    root = ET.parse(path).getroot()
    images = []
    seen_topics = set()
    errors: list[str] = []
    for topic in root.findall(".//EmbedderTopicResult"):
        topic_id = topic.attrib.get("topic", "").strip()
        if topic_id in seen_topics or topic_id not in instructions:
            raise ValueError(f"{path}: duplicate topic or topic missing from instructions: {topic_id!r}")
        seen_topics.add(topic_id)
        instruction = instructions[topic_id]
        for image in topic.findall("Image"):
            where = f"{topic_id} ({image.attrib.get('filename', '?')})"
            try:
                length = int(image.attrib["payloadLength"])
                bits = image.attrib["payloadValue"].strip()
                image_file = filename(image.attrib["filename"])
                clean_file = filename(image.attrib["filename_unwatermarked"])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}: {where}: missing or invalid Image attribute: {exc}") from exc
            if length == 0 and bits == "0":
                bits = ""
            if instruction.payload_length is not None and length != instruction.payload_length:
                errors.append(f"{where}: payloadLength {length} != {instruction.payload_length} in instructions.xml")
                continue
            if length < 0 or len(bits) != length or set(bits) - {"0", "1"}:
                errors.append(f"{where}: payloadValue is not {length} binary digits")
                continue
            if instruction.payload_bits and length and bits != instruction.payload_bits:
                wrong = sum(a != b for a, b in zip(bits, instruction.payload_bits))
                errors.append(f"{where}: payloadValue differs from instructions.xml in {wrong}/{length} bits")
                continue
            if gt_from_instructions:
                if instruction.payload_length is None:
                    raise ValueError(f"instructions.xml has no payload for {topic_id}")
                length, bits = instruction.payload_length, instruction.payload_bits or ""
            images.append(SubmissionImage(topic_id, image_file, clean_file, length, bits))
    if errors:
        shown = "\n  ".join(errors[:8])
        more = f"\n  ... and {len(errors) - 8} more" if len(errors) > 8 else ""
        raise ValueError(
            f"{path}: {len(errors)} image(s) carry a payload that differs from instructions.xml "
            f"(embed exactly the payload of each topic in inputs/instructions.xml / payloads CSV):\n  {shown}{more}"
        )
    if not images:
        raise ValueError(f"{path}: no submitted images")
    return images


# ---------------------------------------------------------------- external submissions (--submission_dir)
def submission_metadata(path: Path) -> dict:
    """teamName and the EmbedderRunResult attributes of a submission.xml (used when the decoder has no metadata())."""
    root = ET.parse(path).getroot()
    run = root.find("EmbedderRunResult")
    if run is None:
        raise ValueError(f"{path}: no <EmbedderRunResult>")
    return {"teamName": root.get("teamName", ""), **{key: run.get(key, "") for key in RUN_ATTRIBUTES}}


def run_metadata(adapter, run_dir: Path, manifest: dict) -> dict:
    """Team/run metadata for meta.json and the leaderboard.

    External submissions: always from submission.xml (the teammate's embedder made it).
    Own runs: adapter.metadata(), or submission.xml when the adapter does not implement metadata().
    """
    if manifest.get("source") == EXTERNAL_SOURCE:
        return submission_metadata(run_dir / "inputs/submission.xml")
    try:
        return adapter.metadata()
    except NotImplementedError:
        return submission_metadata(run_dir / "inputs/submission.xml")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:  # header only
        return image.size


def _relink(link: Path, target: Path) -> None:
    """Point `link` at `target`. Only ever removes a symlink, never a real file or folder."""
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"{link} exists and is not a symlink; refusing to replace it")
    link.symlink_to(target)


def check_submission(sub: Path, instructions: dict[str, Instruction],
                     catalog: dict[str, tuple[ImageRecord, Path]], val_set: str) -> list[SubmissionImage]:
    """Check an external submission folder against our val set before evaluating it. Raises ValueError."""
    xml_path = sub / "inputs/submission.xml"
    marked_dir = sub / "datasets/watermarked"
    if not xml_path.is_file():
        raise FileNotFoundError(f"{xml_path} not found (a NIST submission folder needs inputs/submission.xml)")
    if not marked_dir.is_dir():
        raise FileNotFoundError(f"{marked_dir} not found (a NIST submission folder needs datasets/watermarked/)")

    own_instructions = sub / "inputs/instructions.xml"
    if own_instructions.is_file():
        theirs = read_instructions(own_instructions)
        differ = sorted(set(theirs) ^ set(instructions)) + sorted(
            key for key in set(theirs) & set(instructions) if theirs[key] != instructions[key])
        if differ:
            raise ValueError(
                f"{own_instructions} differs from the {val_set} instructions in {len(differ)} topic(s), "
                f"e.g. {differ[:5]}. Embed with our inputs/instructions.xml, or pick the matching --val_set."
            )
        print(f"{own_instructions}: same topics and payloads as the {val_set} instructions", flush=True)

    # Ground truth comes only from OUR instructions; submission.xml payloads are only compared.
    submission = read_submission(xml_path, instructions, gt_from_instructions=True)

    errors: list[str] = []
    seen: dict[str, str] = {}
    for image in submission:
        expected = instructions[image.topic_id].image_file
        if image.clean_file != expected:
            errors.append(f"{image.topic_id}: filename_unwatermarked {image.clean_file!r} != {expected!r} in instructions.xml")
            continue
        if expected not in catalog:
            errors.append(f"{image.topic_id}: image {expected!r} is not in the {val_set} val set")
            continue
        prefix = f"{image.topic_id}.image{Path(expected).stem}."
        if not Path(image.image_file).name.startswith(prefix):
            errors.append(f"{image.topic_id}: watermarked filename {image.image_file!r} should look like "
                          f"{prefix}1.watermarked.webp")
            continue
        if image.image_file in seen:
            errors.append(f"{image.topic_id}: {image.image_file!r} is also used by {seen[image.image_file]}")
            continue
        seen[image.image_file] = image.topic_id
        marked = marked_dir / image.image_file
        if not marked.is_file():
            errors.append(f"{image.topic_id}: missing {marked}")
            continue
        try:
            marked_size, clean_size = _image_size(marked), _image_size(catalog[expected][1])
        except OSError as exc:
            errors.append(f"{image.topic_id}: cannot read {marked}: {exc}")
            continue
        if marked_size != clean_size:
            errors.append(f"{image.topic_id}: {image.image_file} is {marked_size[0]}x{marked_size[1]}, "
                          f"the original {expected} is {clean_size[0]}x{clean_size[1]} (keep the resolution)")
    if errors:
        shown = "\n  ".join(errors[:10])
        more = f"\n  ... and {len(errors) - 10} more" if len(errors) > 10 else ""
        raise ValueError(f"{sub}: {len(errors)} problem(s) in the submission:\n  {shown}{more}")
    if not any(str(image.image_file).lower().endswith(".webp") for image in submission):
        print(f"warning: {sub} has no .webp images; NIST expects lossless WebP", flush=True)
    return submission


def prepare_submission_run(args: argparse.Namespace) -> Path:
    """Check --submission_dir and create (or refresh) its run folder; return the run folder.

    The run folder links to the submission (datasets/watermarked -> the submission's folder,
    inputs/submission.xml -> the submission's XML) and to our clean val images. No WebP is copied.
    """
    bench_root = args.bench_root.resolve()
    sub = args.submission_dir.expanduser().resolve(strict=True)
    if args.custom_val_dir is not None:
        val_set = "custom"
        catalog = discover_images(args.custom_val_dir.resolve())
    else:
        val_set = args.val_set or "nist_bench"
        catalog = read_val_manifest(bench_root) if val_set == "nist_bench" else discover_images(ALT_VAL_DIRS[val_set])

    if args.out_dir is not None:
        run_dir = args.out_dir.expanduser().resolve()
    else:
        tag = args.tag or f"{sub.name}__{adapter_label(args)}"
        if Path(tag).name != tag or tag in {".", ".."}:
            raise ValueError("--tag must be a single directory name")
        run_dir = (bench_root / "runs" / tag).resolve()
    if run_dir == sub or sub in run_dir.parents or run_dir in sub.parents:
        raise ValueError(f"The run folder {run_dir} must be outside the submission folder {sub} (and not contain it)")

    with TemporaryDirectory(prefix=".instructions-") as tmp:
        if val_set == "nist_bench":
            instructions_source = bench_root / "inputs/instructions.xml"
        else:  # deterministic: the same file embed_submission.py writes for this val set
            instructions_source = Path(tmp) / "instructions.xml"
            write_instructions(catalog, instructions_source)
        instructions = read_instructions(instructions_source)
        submission = check_submission(sub, instructions, catalog, val_set)
        wanted = getattr(args, "payload_lengths", None)
        if wanted and not any(image.payload_length in wanted for image in submission):
            found = sorted({image.payload_length for image in submission})
            raise ValueError(f"{sub}: --payload_lengths {','.join(map(str, wanted))} matches no image; "
                             f"the submission has payload lengths {found}")

        manifest_path = run_dir / "embed_manifest.json"
        if run_dir.exists() and any(run_dir.iterdir()):
            old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
            same = (old.get("source") == EXTERNAL_SOURCE and old.get("submission_dir") == str(sub)
                    and old.get("val_set") == val_set)
            if not same:
                raise FileExistsError(
                    f"Run folder {run_dir} is not empty and is not a --submission_dir run of {sub} on {val_set}. "
                    "Pick another --out_dir / --tag."
                )
            print(f"Reusing run folder {run_dir} (links refreshed, old outputs are replaced)", flush=True)
        for relative in ("configs", "datasets/unwatermarked", "inputs"):
            (run_dir / relative).mkdir(parents=True, exist_ok=True)
        for name in CONFIG_FILES:
            shutil.copy2(bench_root / "configs" / name, run_dir / "configs" / name)
        if val_set == "nist_bench":
            _relink(run_dir / "inputs/instructions.xml", instructions_source)
        else:
            target = run_dir / "inputs/instructions.xml"
            if target.is_symlink():
                target.unlink()
            shutil.copyfile(instructions_source, target)
    _relink(run_dir / "inputs/submission.xml", sub / "inputs/submission.xml")
    _relink(run_dir / "datasets/watermarked", sub / "datasets/watermarked")
    for image in submission:
        link = run_dir / "datasets/unwatermarked" / image.clean_file
        clean = catalog[image.clean_file][1].resolve(strict=True)
        if not (link.is_symlink() and link.resolve() == clean):
            _relink(link, clean)

    lengths = sorted({image.payload_length for image in submission})
    write_json(manifest_path, {
        "tag": run_dir.name,
        "source": EXTERNAL_SOURCE,
        "submission_dir": str(sub),
        "submission_xml_sha256": _sha256(sub / "inputs/submission.xml"),
        "val_set": val_set,
        "custom_val_dir": str(args.custom_val_dir.resolve()) if args.custom_val_dir else None,
        "payload_lengths": lengths,
        "n_topics": len({image.topic_id for image in submission}),
        "n_images": len({image.clean_file for image in submission}),
        "images": {name: asdict(record) for name, (record, _) in catalog.items()},
        "is_full_topics": {image.topic_id for image in submission} == set(instructions),
        "adapter_metadata": submission_metadata(sub / "inputs/submission.xml"),
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"Submission {sub}: {len(submission)} images, {len({i.clean_file for i in submission})} originals, "
          f"payload_lengths from submission.xml = {lengths}, val_set = {val_set}", flush=True)
    print(f"Run folder: {run_dir} (WebPs are linked, not copied)", flush=True)
    return run_dir


def map_images(
    submission: list[SubmissionImage], instructions: dict[str, Instruction],
    manifest: dict, bench_root: Path,
) -> tuple[dict[str, ImageRecord], str]:
    clean_to_ref = {
        image.clean_file: instructions[image.topic_id].image_file or image.clean_file
        for image in submission
    }
    if "images" in manifest:
        catalog = {name: ImageRecord(**record) for name, record in manifest["images"].items()}
        records = {name: catalog.get(name) or catalog[ref] for name, ref in clean_to_ref.items()}
        return records, manifest.get("val_set", "external")

    # An external submission can use the original val filenames or rename its clean files
    # while retaining the reference names in instructions.xml.
    catalog = {name: record for name, (record, _) in read_val_manifest(bench_root).items()}
    references = dict.fromkeys(
        [i.image_file for i in instructions.values() if i.image_file] + list(clean_to_ref.values())
    )
    known = {
        ref: catalog[Path(ref).name] for ref in references if Path(ref).name in catalog
    }
    for name, ref in clean_to_ref.items():
        if ref not in known and Path(name).name in catalog:
            known[ref] = catalog[Path(name).name]
    val_set = "nist_bench" if all(ref in known for ref in clean_to_ref.values()) else "external"
    used_indices = {record.img_idx for record in known.values()}
    available_indices = (idx for idx in count() if idx not in used_indices)
    for ref in references:
        if ref not in known:
            known[ref] = ImageRecord(next(available_indices), image_category(Path(ref)))
    return {name: known[ref] for name, ref in clean_to_ref.items()}, val_set


def select_settings(mode: str, bench_root: Path) -> tuple[list[Setting], set[int] | None]:
    if mode == "main":
        return get_settings(groups=("clean", "main")), None
    return get_settings(), None


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def fidelity(run_dir: Path, bench_root: Path, samples: list[SubmissionImage],
             records: dict[str, ImageRecord], device: str) -> dict:
    import lpips
    from skimage.metrics import structural_similarity
    import torch

    alex = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    robust = lpips.LPIPS(net="alex", verbose=False).eval()
    weights = torch.load(bench_root / "weights/rlpips_alex_linf_x0_x1.pth", map_location="cpu", weights_only=True)
    missing, unexpected = robust.load_state_dict(weights, strict=False)
    if unexpected or set(missing) - {"scaling_layer.shift", "scaling_layer.scale"}:
        raise ValueError(f"Incompatible R-LPIPS checkpoint: missing={missing}, unexpected={unexpected}")
    robust = robust.to(device)

    def normalized(image: np.ndarray):
        return torch.from_numpy(image).to(device=device, dtype=torch.float32).permute(2, 0, 1)[None].div_(127.5).sub_(1.0)

    per_topic = []
    with torch.inference_mode():
        for sample in samples:
            orig = read_rgb(run_dir / "datasets/unwatermarked" / sample.clean_file)
            marked = read_rgb(run_dir / "datasets/watermarked" / sample.image_file)
            if marked.shape != orig.shape:
                raise ValueError(f"{sample.topic_id}: different fidelity input shapes: {orig.shape}, {marked.shape}")
            error = np.subtract(orig, marked, dtype=np.float64)
            mse = float(np.mean(np.square(error, out=error)))
            psnr = 100.0 if mse <= 1e-12 else 10.0 * math.log10(255.0 ** 2 / mse)
            ssim = float(structural_similarity(orig, marked, channel_axis=2, data_range=255))
            x, y = normalized(orig), normalized(marked)
            record = records[sample.clean_file]
            per_topic.append({
                "topic_id": sample.topic_id, "image_file": sample.image_file,
                "img_idx": record.img_idx, "category": record.category,
                "payload_length": sample.payload_length, "psnr": psnr, "ssim": ssim,
                "lpips": alex(x, y).item(), "r_lpips": robust(x, y).item(),
            })
    return summarize_fidelity(per_topic)


def summarize_fidelity(per_topic: list[dict]) -> dict:
    groups = {
        "overall": per_topic,
        **{category: [r for r in per_topic if r["category"] == category] for category in CATEGORIES},
        **{f"len_{length}": [r for r in per_topic if r["payload_length"] == length] for length in (0, 64, 256)},
    }
    summary = {
        name: {
            "n": len(rows),
            **{metric: float(np.mean([row[metric] for row in rows])) if rows else None
               for metric in FIDELITY_METRICS},
        }
        for name, rows in groups.items()
    }
    return {"summary": summary, "per_topic": per_topic}


def checked_output(output, length: int, context: str) -> tuple[str, float, float | None]:
    def score(value, field: str) -> float:
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not math.isfinite(value) or not 0.0 <= value <= 1.0):
            raise ValueError(f"{context}: {field} must be a finite number in [0, 1], got {value!r}")
        return float(value)

    payload = output.extracted_payload
    if not isinstance(payload, str) or len(payload) != length or set(payload) - {"0", "1"}:
        raise ValueError(f"{context}: expected a binary payload of length {length}, got {payload!r}")
    detection = score(output.detection_score, "detection_score")
    if length == 0:
        if output.payload_score is not None:
            raise ValueError(f"{context}: zero-bit payload_score must be None")
        return payload, detection, None
    return payload, detection, score(output.payload_score, "payload_score")


def attack_image(setting: Setting, image: np.ndarray, img_idx: int, device: str) -> np.ndarray:
    # Give each positive and negative its own generator initialized with the same image seed.
    rng = setting.rng(img_idx)
    if setting.kind == "np":
        attacked = setting.fn(image, rng)
    else:
        attacked = setting.fn(image, rng, device)
    # The decoder may preprocess in place. Keep the source available for every setting.
    if np.shares_memory(attacked, image) or not attacked.flags.writeable:
        return attacked.copy()
    return attacked


@dataclass
class _Chunk:
    is_watermarked: bool
    items: list                 # SubmissionImage (positive) or clean filename (negative)
    paths: list[Path]           # run_dir-relative image paths
    indices: list[int]          # img_idx per image (attack seed)
    end: int                    # images done after this chunk, for progress lines
    total: int


def _attack_from(setting: Setting, source: Future, img_idx: int, device: str) -> np.ndarray:
    return attack_image(setting, source.result(), img_idx, device)


def _read_only(path: Path) -> np.ndarray:
    image = read_rgb(path)
    image.setflags(write=False)  # shared by concurrent attacks: an in-place attack would raise, not corrupt
    return image


def decode_attacks(run_dir: Path, staging: Path, samples: list[SubmissionImage],
                   records: dict[str, ImageRecord], settings: list[Setting],
                   adapter, args: argparse.Namespace, attacks_header: bool = True) -> None:
    """Attack, decode and write every (setting, image) pair as a CPU -> GPU pipeline.

    attacks_header=False (GPU shards) leaves the header out of results_all_attacks.csv.gz, so the parent
    can append the shard files byte for byte (gzip members) instead of re-compressing them.

    Batches are the same as the plain loop: one batch = one setting x one chunk of up to --dec_batch
    images, positives first, then clean originals, settings in spec order inside each chunk. Batches are
    decoded and written in that order, so rows and their order match the plain loop. Only timing changes:
      * CPU ("np") attacks for the next --lookahead batches run on the thread pool while this thread
        waits for / decodes the current batch, so CPU threads do not stop at every setting boundary.
      * Images of the current and next chunk are read on a small I/O pool.
      * "icip" attacks (torch on the GPU) run on this thread in batch order, as before.
    Attack seeds depend only on (setting, img_idx), so outputs do not depend on this schedule.
    """
    lengths = sorted({sample.payload_length for sample in samples})
    names = sorted({sample.clean_file for sample in samples}, key=lambda name: (records[name].img_idx, name))
    size = args.dec_batch

    chunks: list[_Chunk] = []
    for offset in range(0, len(samples), size):
        part = samples[offset:offset + size]
        chunks.append(_Chunk(True, part, [Path("datasets/watermarked") / s.image_file for s in part],
                             [records[s.clean_file].img_idx for s in part], offset + len(part), len(samples)))
    for offset in range(0, len(names), size):
        part = names[offset:offset + size]
        chunks.append(_Chunk(False, part, [Path("datasets/unwatermarked") / n for n in part],
                             [records[n].img_idx for n in part], offset + len(part), len(names)))
    jobs = [(cid, setting) for cid in range(len(chunks)) for setting in settings]

    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        ThreadPoolExecutor(max_workers=4) as io_pool,
        (staging / "results.csv").open("w", newline="", encoding="utf-8") as clean_csv,
        gzip.open(staging / "results_all_attacks.csv.gz", "wt", newline="", encoding="utf-8") as attacks_csv,
    ):
        clean_writer = csv.writer(clean_csv)
        attacks_writer = csv.writer(attacks_csv)
        clean_writer.writerow(RESULT_COLUMNS)
        if attacks_header:
            attacks_writer.writerow(ATTACK_COLUMNS)

        def write(setting: Setting, is_watermarked: bool, topic_id: str, record: ImageRecord,
                  length: int, bits: str, path: Path, output) -> None:
            fields = (path.as_posix(), *checked_output(output, length, f"{setting.key} / {topic_id} / {path}"))
            attacks_writer.writerow((
                setting.key, setting.group, setting.cat, setting.aid, setting.name, setting.level, setting.desc,
                int(is_watermarked), topic_id, record.img_idx, record.category, length, bits, *fields,
            ))
            if is_watermarked and setting.group == "clean":
                clean_writer.writerow(fields)

        sources: dict[int, list[Future]] = {}

        def ensure_sources(cid: int) -> None:
            if cid < len(chunks) and cid not in sources:
                sources[cid] = [io_pool.submit(_read_only, run_dir / path) for path in chunks[cid].paths]

        pending: deque = deque()
        next_job = 0

        def submit(limit: int) -> None:
            nonlocal next_job
            while next_job < len(jobs) and len(pending) < limit:
                cid, setting = jobs[next_job]
                ensure_sources(cid)
                ensure_sources(cid + 1)
                futures = None
                if setting.kind == "np":
                    futures = [pool.submit(_attack_from, setting, source, idx, args.device)
                               for source, idx in zip(sources[cid], chunks[cid].indices, strict=True)]
                pending.append((cid, setting, futures))
                next_job += 1

        while True:
            submit(args.lookahead + 1)  # the batch decoded next + `lookahead` batches attacked meanwhile
            if not pending:
                break
            cid, setting, futures = pending.popleft()
            chunk = chunks[cid]
            if futures is None:
                attacked = [attack_image(setting, source.result(), idx, args.device)
                            for source, idx in zip(sources[cid], chunk.indices, strict=True)]
            else:
                attacked = [future.result() for future in futures]

            if chunk.is_watermarked:
                decoded = adapter.decode_batch(attacked, [sample.payload_length for sample in chunk.items])
                if len(decoded) != len(chunk.items):
                    raise ValueError(f"{setting.key}: decode_batch returned {len(decoded)} outputs for {len(chunk.items)} images")
                for sample, path, output in zip(chunk.items, chunk.paths, decoded, strict=True):
                    write(setting, True, sample.topic_id, records[sample.clean_file],
                          sample.payload_length, sample.payload_bits, path, output)
            else:
                decoded = adapter.decode_unwatermarked_all_lengths(attacked, lengths=lengths)
                if set(decoded) != set(lengths) or any(len(outputs) != len(chunk.items) for outputs in decoded.values()):
                    raise ValueError(f"{setting.key}: negative decoder outputs do not match requested image and length counts")
                for length in lengths:
                    for name, path, output in zip(chunk.items, chunk.paths, decoded[length], strict=True):
                        record = records[name]
                        write(setting, False, f"neg_{record.img_idx}_len_{length}", record, length, "", path, output)
            del attacked, decoded

            if setting is settings[-1]:  # chunk finished: free its sources, report like the plain loop
                sources.pop(cid, None)
                kind = "watermarked images" if chunk.is_watermarked else "clean originals"
                print(f"Decoded {chunk.end}/{chunk.total} {kind} across {len(settings)} settings", flush=True)


def merge_shards(shards: Path, total: int, staging: Path, skip_fidelity: bool) -> dict:
    """Concatenate per-shard outputs into staging/; return the adapter metadata (equal across shards)."""
    per_topic: list[dict] = []
    metadata = None
    header = io.StringIO()
    csv.writer(header).writerow(ATTACK_COLUMNS)
    with (
        (staging / "results.csv").open("w", newline="", encoding="utf-8") as clean_out,
        (staging / "results_all_attacks.csv.gz").open("wb") as attacks_out,
    ):
        clean_writer = csv.writer(clean_out)
        clean_writer.writerow(RESULT_COLUMNS)
        # A gzip file may hold several members; readers decompress them as one stream.
        attacks_out.write(gzip.compress(header.getvalue().encode("utf-8")))
        for index in range(total):
            part = shards / f"shard_{index}"
            with (part / "results.csv").open(newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                if tuple(next(reader)) != RESULT_COLUMNS:
                    raise ValueError(f"{part}/results.csv: unexpected header")
                clean_writer.writerows(reader)
            with (part / "results_all_attacks.csv.gz").open("rb") as fh:
                shutil.copyfileobj(fh, attacks_out)
            if not skip_fidelity:
                per_topic += json.loads((part / "fidelity.json").read_text(encoding="utf-8"))["per_topic"]
            shard_metadata = json.loads((part / "adapter_metadata.json").read_text(encoding="utf-8"))
            if metadata is None:
                metadata = shard_metadata
            elif shard_metadata != metadata:
                raise ValueError("Evaluation shards report different adapter metadata")
    if not skip_fidelity:
        per_topic.sort(key=lambda row: (row["img_idx"], row["topic_id"]))
        write_json(staging / "fidelity.json", summarize_fidelity(per_topic))
    return metadata


def package_versions() -> dict:
    distributions = {
        "pillow": ("pillow",), "opencv": (
            "opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless",
        ),
        "numpy": ("numpy",), "torch": ("torch",), "torchvision": ("torchvision",),
        "kornia": ("kornia",), "lpips": ("lpips",),
        "scikit_image": ("scikit-image",), "scipy": ("scipy",),
    }
    versions = {"python": platform.python_version()}
    for name, packages in distributions.items():
        versions[name] = None
        for package in packages:
            try:
                versions[name] = version(package)
                break
            except PackageNotFoundError:
                continue
    if versions["opencv"] is None:
        import cv2
        versions["opencv"] = cv2.__version__
    return versions


def evaluate_run(run_dir: Path, args: argparse.Namespace) -> None:
    start = perf_counter()
    bench_root = args.bench_root.resolve()
    embed_path = run_dir / "embed_manifest.json"
    manifest = json.loads(embed_path.read_text(encoding="utf-8")) if embed_path.is_file() else {}
    mode = args.mode or manifest.get("mode", "main")
    if mode not in MODES:
        raise ValueError(f"Unknown evaluation mode {mode!r}")

    external = manifest.get("source") == EXTERNAL_SOURCE
    # External runs: inputs/instructions.xml is OUR file (linked or regenerated by prepare_submission_run),
    # and the ground-truth payloads come only from it.
    instructions = read_instructions(run_dir / "inputs/instructions.xml")
    submission = read_submission(run_dir / "inputs/submission.xml", instructions, gt_from_instructions=external)
    topic_ids = {image.topic_id for image in submission}
    validator_output = None
    if not args.skip_validator and args.shard is None:
        validator_output = run_validator(run_dir, bench_root, topic_ids == set(instructions))

    records, val_set = map_images(submission, instructions, manifest, bench_root)
    settings, indices = select_settings(mode, bench_root)
    if args.limit_settings:
        settings = settings[:args.limit_settings]
    # --payload_lengths 256: evaluate only those topics; tau then comes from those lengths' negatives only.
    wanted_lengths = getattr(args, "payload_lengths", None)
    samples = [
        image for image in submission
        if (indices is None or records[image.clean_file].img_idx in indices)
        and (not wanted_lengths or image.payload_length in wanted_lengths)
    ]
    samples.sort(key=lambda image: records[image.clean_file].img_idx)
    if not samples:
        raise ValueError(f"No submitted images match mode {mode}"
                         + (f" and --payload_lengths {list(wanted_lengths)}" if wanted_lengths else ""))
    names = sorted({image.clean_file for image in samples}, key=lambda name: (records[name].img_idx, name))
    limit_imgs = getattr(args, "limit_imgs", 0) or 0
    if limit_imgs:  # debug subset: the first N submitted originals by img_idx, with all of their topics
        names = names[:limit_imgs]
        kept = set(names)
        samples = [image for image in samples if image.clean_file in kept]

    if args.shard is not None:  # one GPU shard: a pixel-balanced set of clean images with all of their topics
        index, total = args.shard
        topics_per_image = {name: 0 for name in names}
        for image in samples:
            topics_per_image[image.clean_file] += 1
        weights = [image_pixels(run_dir / "datasets/unwatermarked" / name) * (topics_per_image[name] + 1)
                   for name in names]  # positives + one clean pass per image
        mine = set(balanced_shard(names, weights, index, total))
        samples = [image for image in samples if image.clean_file in mine]
        out = run_dir / ".shards" / f"shard_{index}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        adapter = load_adapter(args)
        write_json(out / "adapter_metadata.json", run_metadata(adapter, run_dir, manifest))
        if not args.skip_fidelity:
            write_json(out / "fidelity.json", fidelity(run_dir, bench_root, samples, records, args.device))
        decode_attacks(run_dir, out, samples, records, settings, adapter, args, attacks_header=False)
        print(f"Shard {index}/{total} done: {len(mine)} images, {len(samples)} topics", flush=True)
        return

    evaluated_topics = {image.topic_id for image in samples}
    # Kit v1.2: fewer images than the full val set without --limit_imgs = incomplete submission, NOT comparable.
    coverage = kit_integrity.image_coverage(run_dir / "inputs/instructions.xml", evaluated_topics)
    incomplete = bool(coverage and not coverage["complete"]
                      and not kit_integrity.debug_subset(manifest.get("kit_integrity"), limit_imgs))
    if incomplete:
        bar = "!" * 100
        print(f"{bar}\nWARNING [kit check, eval]: {coverage['message']}.\n"
              "This run is NOT COMPARABLE with other team results. The run continues.\n"
              "The reason is recorded in meta.json / summary.json (kit_integrity, image_coverage).\n"
              f"{bar}", flush=True)
    gpus = list(args.gpus or ())[:len(names)]
    with TemporaryDirectory(prefix=".evaluation-", dir=run_dir) as directory:
        staging = Path(directory)
        if gpus:
            shards = run_dir / ".shards"
            if shards.exists():
                shutil.rmtree(shards)
            run_on_gpus(
                Path(__file__).resolve(), shard_argv(run_dir, args), gpus,
                lambda index, total: ["--shard", f"{index}/{total}", "--skip_validator"],
                run_dir / "logs", "eval",
            )
            adapter_metadata = merge_shards(shards, len(gpus), staging, args.skip_fidelity)
            shutil.rmtree(shards)
        else:
            adapter = load_adapter(args)
            adapter_metadata = run_metadata(adapter, run_dir, manifest)
            if not args.skip_fidelity:
                write_json(staging / "fidelity.json", fidelity(run_dir, bench_root, samples, records, args.device))
            decode_attacks(run_dir, staging, samples, records, settings, adapter, args)
        integrity = kit_integrity.merge(manifest.get("kit_integrity"), KIT_INTEGRITY)
        if incomplete:
            integrity = kit_integrity.mark_incomplete(integrity, coverage["message"])
        write_json(staging / "meta.json", {
            "tag": manifest.get("tag", run_dir.name),
            "mode": mode, "val_set": val_set,
            "spec_version": SPEC_VERSION, "spec_seed": SPEC_SEED,
            "n_images": len({image.clean_file for image in samples}),
            "n_topics": len(evaluated_topics),
            "payload_lengths": sorted({image.payload_length for image in samples}),
            "n_settings": len(settings), "is_full_topics": evaluated_topics == set(instructions),
            "adapter_metadata": adapter_metadata, "validator_output": validator_output,
            "source": manifest.get("source", "embed_submission"),
            "submission_dir": manifest.get("submission_dir"),
            "submission_xml_sha256": manifest.get("submission_xml_sha256"),
            "ground_truth_from": "inputs/instructions.xml" if external else "inputs/submission.xml (checked against instructions.xml)",
            "limit_imgs": limit_imgs,
            "payload_lengths_filter": list(wanted_lengths) if wanted_lengths else None,
            # Team kit integrity (warn only): this eval + the embed stage of our own runs.
            "kit_integrity": integrity,
            "comparable": False if incomplete else kit_integrity.comparable(integrity),
            "image_coverage": coverage,
            "gpus": gpus or None, "workers_per_process": args.workers,
            "versions": package_versions(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_total_sec": perf_counter() - start,
            "cli_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        })
        outputs = run_dir / "outputs"
        outputs.mkdir(exist_ok=True)
        for name in ("results.csv", "results_all_attacks.csv.gz"):
            (staging / name).replace(outputs / name)
        if args.skip_fidelity:
            (run_dir / "fidelity.json").unlink(missing_ok=True)
        else:
            (staging / "fidelity.json").replace(run_dir / "fidelity.json")
        (staging / "meta.json").replace(run_dir / "meta.json")

    # The prior score describes a different evaluation after the raw results are replaced.
    for name in ("summary.json", "per_setting.csv", "report.md"):
        (run_dir / name).unlink(missing_ok=True)
    if not args.skip_score:
        from score import score_run

        score_run(run_dir)


def shard_argv(run_dir: Path, args: argparse.Namespace) -> list[str]:
    """This command line for GPU shards: the prepared --run_dir instead of --submission_dir, concrete --workers."""
    argv = list(sys.argv[1:])
    for name in ("--run_dir", "--submission_dir", "--out_dir", "--tag", "--val_set", "--custom_val_dir", "--workers"):
        argv = strip_option(argv, name)
    return [*argv, "--run_dir", str(run_dir), "--workers", str(args.workers)]


def main() -> None:
    # allow_abbrev=False: GPU shards rebuild this command line by option name (shard_argv).
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run_dir", type=Path, help="Run folder made by embed_submission.py")
    add_submission_args(target)
    add_shared_args(parser)
    add_eval_args(parser)
    external = parser.add_argument_group("--submission_dir options")
    external.add_argument("--tag", help="Run name under <bench_root>/runs (default: <submission folder>__<adapter>)")
    external.add_argument("--out_dir", type=Path, help="Run folder for the outputs (overrides --tag)")
    val = external.add_mutually_exclusive_group()
    val.add_argument("--val_set", choices=("nist_bench", *ALT_VAL_DIRS), default=None,
                     help="Val set the submission was embedded on (default nist_bench)")
    val.add_argument("--custom_val_dir", type=Path)
    parser.add_argument("--limit_imgs", type=nonnegative_int, default=0,
                        help="Debug: evaluate only the first N submitted originals (by img_idx)")
    parser.add_argument("--payload_lengths", type=payload_lengths_arg, default=None,
                        help="Evaluate only these payload lengths of the submission, e.g. 256 "
                             "(default: every length in submission.xml)")
    args = parser.parse_args()
    if args.run_dir is not None and (args.tag or args.out_dir or args.val_set or args.custom_val_dir):
        parser.error("--tag, --out_dir, --val_set and --custom_val_dir apply to --submission_dir only")
    if args.shard is None:
        try:
            resolve_resources(args)
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    elif args.workers == "auto" or args.gpus == "auto":
        parser.error("shards need concrete --workers and no --gpus")
    if args.shard is None:  # once, in the parent process; warns only, never stops the run
        global KIT_INTEGRITY
        KIT_INTEGRITY = kit_integrity.check(args, "eval")
    if args.submission_dir is not None:
        try:
            run_dir = prepare_submission_run(args)
        except (ValueError, FileNotFoundError, FileExistsError) as exc:  # submission problems: message, no traceback
            sys.exit(f"eval_submission.py: error: {exc}")
    else:
        run_dir = args.run_dir.resolve(strict=True)
    if args.shard is not None:  # the parent process holds the run lock
        evaluate_run(run_dir, args)
        return
    fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        evaluate_run(run_dir, args)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
