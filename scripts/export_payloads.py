"""Write the message (payload) each val image must carry as an easy-to-read CSV.

The source of truth is inputs/instructions.xml (topic -> image, payload length, payload bits).
This script only re-formats it, one row per topic:

    topic, image, payload_length, payload_bits, watermarked_filename

  * image: the clean val image to embed into (val/<Camera_Capture|Synthetic>/<image>).
  * payload_bits: the exact '0'/'1' string to embed; empty for zero-bit topics
    (write payloadValue="0" for them in submission.xml).
  * watermarked_filename: the file name the bench expects in datasets/watermarked/.

Usage:
    python scripts/export_payloads.py                              # -> inputs/payloads_nist_bench.csv
    python scripts/export_payloads.py --custom_val_dir my_imgs/    # also writes inputs/instructions_custom.xml
    python scripts/export_payloads.py --out my_payloads.csv

For --custom_val_dir the instructions are generated (deterministically, the same file
embed_submission.py and eval_submission.py --submission_dir use), and written next to the CSV.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

from embed_submission import (
    ALT_VAL_DIRS, BENCH_ROOT, discover_images, read_instructions, read_val_manifest, write_instructions,
)

COLUMNS = ("topic", "image", "payload_length", "payload_bits", "watermarked_filename")


def topic_number(topic_id: str) -> int:
    match = re.fullmatch(r"topic_(\d+)", topic_id)
    return int(match.group(1)) if match else 1 << 62


def export(bench_root: Path, val_set: str, custom_val_dir: Path | None, out: Path | None) -> Path:
    bench_root = bench_root.resolve()
    name = "custom" if custom_val_dir else val_set
    inputs = bench_root / "inputs"
    if name == "nist_bench":
        instructions_path = inputs / "instructions.xml"
    else:
        folder = custom_val_dir.resolve() if custom_val_dir else ALT_VAL_DIRS[val_set]
        instructions_path = (out.parent if out else inputs) / f"instructions_{name}.xml"
        instructions_path.parent.mkdir(parents=True, exist_ok=True)
        write_instructions(discover_images(folder), instructions_path)
        print(f"Wrote {instructions_path}")
    instructions = read_instructions(instructions_path)
    if name == "nist_bench":
        known = read_val_manifest(bench_root)
        missing = sorted({t.image_file for t in instructions.values()} - set(known))
        if missing:
            raise ValueError(f"{instructions_path} names images missing from the val manifest: {missing[:5]}")

    out = out or inputs / f"payloads_{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for topic in sorted(instructions.values(), key=lambda t: topic_number(t.topic_id)):
            stem = Path(topic.image_file).stem
            writer.writerow((
                topic.topic_id, topic.image_file, topic.payload_length,
                topic.payload_bits or "", f"{topic.topic_id}.image{stem}.1.watermarked.webp",
            ))
    print(f"Wrote {out}: {len(instructions)} topics from {instructions_path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench_root", type=Path, default=BENCH_ROOT)
    val = parser.add_mutually_exclusive_group()
    val.add_argument("--val_set", choices=("nist_bench", *ALT_VAL_DIRS), default="nist_bench")
    val.add_argument("--custom_val_dir", type=Path)
    parser.add_argument("--out", type=Path, help="CSV path (default: <bench_root>/inputs/payloads_<val_set>.csv)")
    args = parser.parse_args()
    export(args.bench_root, args.val_set, args.custom_val_dir, args.out)


if __name__ == "__main__":
    main()
