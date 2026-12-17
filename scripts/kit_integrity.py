"""Team-kit integrity check: WARN ONLY, never blocks a run.

At the start of every embed and eval run, compare this kit with kit_manifest.json (kit root):
  * SHA-256 of every protected file (attacks, scoring and bench scripts, base.py, instructions, val images,
    validator configs, weights, ATTACK_SPEC.md),
  * protected run options (--limit_imgs, --limit_settings, --skip_fidelity, --skip_validator, another val set,
    another --bench_root),
  * spec constants (SPEC_SEED, SPEC_VERSION, PAYLOAD_SEED),
  * library versions (python major.minor, numpy, opencv, pillow, torch, torchvision, kornia, lpips, scikit-image).
Any difference prints one WARNING block and is recorded in meta.json / summary.json as
    "kit_integrity": {"ok", "comparable", "modified_files", "nonstandard_options", "version_diffs",
                      "warnings", ...}, "comparable": bool
"comparable" is false only for modified/added protected files, protected run options, changed spec constants
or (kit v1.2) an incomplete submission: fewer images than the full val set, evaluated without --limit_imgs.
A library version difference NEVER makes a run not comparable (kit v1.1): it is a warning only.
OpenCV / Pillow differences get a stronger warning (they run the JPEG/WebP/resize attacks).
The run always continues. Without kit_manifest.json (normal in the internal bench) the check is skipped
with one info line and "comparable" is null.

한국어 요약: 보호된 파일·옵션이 기준과 다르면 경고하고 "comparable": false 를 남긴다. 실행은 계속된다.
라이브러리 버전 차이는 경고만 한다 ("comparable" 은 그대로 true).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import time
from typing import Iterable

MANIFEST_NAME = "kit_manifest.json"
KIT_VERSION = "1.2"                  # kit release ("1.0" manifests had "nist_bench_kit_v1" here)
KIT_NAME = "nist_bench_kit_v1"
# Protected files, as glob patterns relative to the kit root. User adapters (templates, examples) are NOT here.
PROTECTED_PATTERNS = (
    "nist_attacks.py", "ATTACK_SPEC.md",
    "scripts/*.py",                      # run_bench, embed/eval_submission, score, resources, ... and this file
    "scripts/adapters/__init__.py", "scripts/adapters/base.py",
    "inputs/instructions.xml", "inputs/payloads_*.csv",
    "val/metadata.csv", "val/METADATA.md", "val/*/*.png",
    "manifests/val_manifest.csv", "manifests/val_topics.csv",
    "configs/*", "weights/*",
)
# Library versions that change attack images or fidelity numbers. Python is compared on major.minor only.
VERSION_PACKAGES = {
    "numpy": ("numpy",), "opencv": ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
                                    "opencv-contrib-python-headless"),
    "pillow": ("pillow",), "torch": ("torch",), "torchvision": ("torchvision",), "kornia": ("kornia",),
    "lpips": ("lpips",), "scikit_image": ("scikit-image",),
}


def protected_files(root: Path) -> list[str]:
    found = set()
    for pattern in PROTECTED_PATTERNS:
        found.update(p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file())
    return sorted(found)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_files(root: Path, files: Iterable[str]) -> dict[str, str | None]:
    """{relative path: sha256 or None when missing}. Threads: hashlib releases the GIL on large reads."""
    files = list(files)

    def one(rel: str):
        path = root / rel
        return rel, sha256(path) if path.is_file() else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(one, files))


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name, dists in VERSION_PACKAGES.items():
        versions[name] = None
        for dist in dists:
            try:
                versions[name] = version(dist)
                break
            except PackageNotFoundError:
                continue
    if versions.get("opencv") is None:  # cv2 built or installed without pip metadata
        try:
            import cv2

            versions["opencv"] = cv2.__version__
        except ImportError:
            pass
    return versions


def spec_constants(root: Path) -> dict:
    """Seeds and spec version as the running code sees them."""
    import sys

    for folder in (root / "scripts", root):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    import nist_attacks
    import embed_submission

    return {"SPEC_SEED": nist_attacks.SPEC_SEED, "SPEC_VERSION": nist_attacks.SPEC_VERSION,
            "PAYLOAD_SEED": embed_submission.PAYLOAD_SEED}


def _version_diffs(reference: dict, current: dict) -> dict:
    diffs = {}
    for name, want in reference.items():
        have = current.get(name)
        if name == "python":
            same = have is not None and want is not None and have.split(".")[:2] == want.split(".")[:2]
        else:
            same = have == want
        if not same:
            diffs[name] = {"reference": want, "this_machine": have}
    return diffs


def version_warning(name: str, diff: dict) -> str:
    """One warning text for a library version difference. Never makes the run not comparable."""
    text = f"library version: {name} this machine {diff.get('this_machine')}, reference {diff.get('reference')}"
    if name in ("opencv", "pillow"):
        return ("STRONG WARNING " + text + ". OpenCV/Pillow run the JPEG/WebP/resize attacks, so attack images "
                "and scores can shift a little. Still comparable; mention it when you share the result.")
    if name in ("torch", "torchvision"):
        return (text + ". Warning only. Expected on RTX 50 series (sm_120), which needs a cu128 torch build.")
    return text + ". Warning only."


def is_comparable(record: dict) -> bool:
    """Comparable unless protected files, run options or spec constants differ, the submission is incomplete
    (kit v1.2), or the check failed.

    Works for v1.0 records too (they set "ok" false for version differences): versions are ignored here.
    """
    return (bool(record.get("checked")) and not record.get("modified_files") and not record.get("nonstandard_options")
            and not record.get("incomplete_submission"))


def warning_texts(record: dict | None) -> list[str]:
    """Every warning of a record as plain text lines (for summary.json "warnings")."""
    if not record:
        return []
    out = []
    for err in ([record["error"]] if record.get("error") else []) + list(record.get("errors") or []):
        out.append(f"kit check failed: {err} (NOT COMPARABLE)")
    out += [f"protected file changed: {rel} (NOT COMPARABLE)" for rel in record.get("modified_files") or []]
    out += [f"non-standard run option: {opt} (NOT COMPARABLE)" for opt in record.get("nonstandard_options") or []]
    if record.get("incomplete_submission"):
        out.append(f"{record['incomplete_submission']} (NOT COMPARABLE)")
    out += [version_warning(name, d) for name, d in (record.get("version_diffs") or {}).items()]
    return out


# --------------------------------------------------------------------------------------------------
# Image coverage (kit v1.2): a submission with fewer images than the full val set is not comparable.
# --------------------------------------------------------------------------------------------------
def instruction_topics(instructions_xml: Path) -> dict[str, tuple[int, str]]:
    """{topic id: (payload length, original image file)} from an instructions.xml."""
    import xml.etree.ElementTree as ET

    out = {}
    for topic in ET.parse(instructions_xml).getroot().iter("topic"):
        num, image, payload = topic.findtext("num"), topic.findtext("image"), topic.find("payload")
        if num and image and payload is not None:
            out[num.strip()] = (int(payload.get("length", "0")), image.strip())
    return out


def image_coverage(instructions_xml: Path, evaluated_topics: Iterable[str]) -> dict | None:
    """Evaluated images vs the full set, per evaluated payload length. None when instructions.xml is unreadable.

    Only the payload lengths that were evaluated count (--payload_lengths 256 on all 200 images is complete).
    """
    try:
        topics = instruction_topics(Path(instructions_xml))
    except (OSError, ValueError, SyntaxError):
        return None
    if not topics:
        return None
    expected: dict[int, set] = {}
    for length, image in topics.values():
        expected.setdefault(length, set()).add(image)
    got: dict[int, set] = {}
    for topic in evaluated_topics:
        if topic in topics:
            length, image = topics[topic]
            got.setdefault(length, set()).add(image)
    by_length = {str(pl): {"n_images": len(got[pl]), "n_images_expected": len(expected.get(pl, ()))}
                 for pl in sorted(got)}
    short = [(pl, d) for pl, d in by_length.items() if d["n_images"] < d["n_images_expected"]]
    n_images = len(set().union(*got.values())) if got else 0
    n_expected = len(set().union(*(expected[pl] for pl in got))) if got else 0
    message = None
    if short:
        parts = [f"{d['n_images']} of {d['n_images_expected']} images ({pl}-bit)" for pl, d in short]
        message = ("incomplete submission: " + "; ".join(parts)
                   + ". Submit every image of the val set for a comparable result")
    return {"complete": not short, "n_images": n_images, "n_images_expected": n_expected,
            "by_length": by_length, "message": message}


def debug_subset(record: dict | None, limit_imgs: int | None = 0) -> bool:
    """True when the run already used --limit_imgs (eval or embed stage): an image subset is expected there."""
    if limit_imgs:
        return True
    return any("--limit_imgs" in opt for opt in (record or {}).get("nonstandard_options") or [])


def mark_incomplete(record: dict | None, message: str) -> dict | None:
    """Copy of an integrity record with an incomplete-submission reason (comparable false)."""
    if not record:
        return record
    out = {**record, "incomplete_submission": message, "ok": False}
    out["comparable"] = is_comparable(out)
    out["warnings"] = warning_texts(out)
    return out


def nonstandard_options(args, stage: str, kit_root: Path) -> list[str]:
    """Protected run options that make a result not comparable. --payload_lengths and --mode main/all are allowed."""
    out = []
    if getattr(args, "limit_imgs", 0):
        out.append(f"--limit_imgs {args.limit_imgs} (debug only)")
    if stage == "eval" and getattr(args, "limit_settings", 0):
        out.append(f"--limit_settings {args.limit_settings} (debug only)")
    if stage == "eval" and getattr(args, "skip_fidelity", False):
        out.append("--skip_fidelity (no fidelity numbers)")
    if getattr(args, "skip_validator", False):
        out.append("--skip_validator (official validator not run)")
    mode = getattr(args, "mode", None)
    if mode not in (None, "main", "all"):
        out.append(f"--mode {mode}")
    if getattr(args, "custom_val_dir", None) is not None:
        out.append(f"--custom_val_dir {args.custom_val_dir} (not the kit val set)")
    elif getattr(args, "val_set", None) not in (None, "nist_bench"):
        out.append(f"--val_set {args.val_set}")
    bench_root = getattr(args, "bench_root", None)
    if bench_root is not None and Path(bench_root).resolve() != kit_root:
        out.append(f"--bench_root {bench_root} (not this kit)")
    return out


def check(args, stage: str) -> dict | None:
    """Run the check, print one block (WARNING or OK line), return the record. Never raises."""
    kit_root = Path(__file__).resolve().parents[1]
    manifest_path = kit_root / MANIFEST_NAME
    if not manifest_path.is_file():
        print(f"[kit check] info: no {MANIFEST_NAME} next to scripts/; integrity check skipped", flush=True)
        return None
    start = time.perf_counter()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected: dict = manifest["files"]
        actual = hash_files(kit_root, expected)
        modified = sorted(rel for rel, digest in expected.items() if actual.get(rel) != digest)
        modified = [rel + (" (missing)" if actual.get(rel) is None else "") for rel in modified]
        # New protected files (e.g. another scripts/*.py) are listed too; new val images are ignored by the bench.
        added = sorted(rel for rel in set(protected_files(kit_root)) - set(expected) if not rel.startswith("val/"))
        options = nonstandard_options(args, stage, kit_root)
        try:
            constants = spec_constants(kit_root)
            for key, want in (manifest.get("spec_constants") or {}).items():
                if constants.get(key) != want:
                    options.append(f"spec constant {key} = {constants.get(key)!r} (reference {want!r})")
        except Exception as exc:  # noqa: BLE001 - a broken import is reported, not fatal
            options.append(f"spec constants unreadable: {exc}")
        versions = _version_diffs(manifest.get("reference_versions") or {}, library_versions())
        record = {
            "checked": True, "kit_version": manifest.get("kit_version"), "stage": stage,
            "ok": not (modified or added or options or versions),
            "modified_files": modified + [f"{rel} (added)" for rel in added],
            "nonstandard_options": options, "version_diffs": versions,
            "n_files_checked": len(expected), "check_seconds": round(time.perf_counter() - start, 2),
        }
    except Exception as exc:  # noqa: BLE001 - the check must never stop a run
        record = {"checked": False, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                  "modified_files": [], "nonstandard_options": [], "version_diffs": {}}
    record["comparable"] = is_comparable(record)
    record["warnings"] = warning_texts(record)
    print_record(record, stage)
    return record


def print_record(record: dict, stage: str) -> None:
    if record.get("ok"):
        print(f"[kit check] OK ({stage}): {record['n_files_checked']} protected files, options and library "
              f"versions match kit {record.get('kit_version')} ({record['check_seconds']:.2f} s)", flush=True)
        return
    bar = "!" * 100
    if is_comparable(record):
        lines = [bar, f"WARNING [kit check, {stage}]: library versions differ from the reference. "
                      "The run stays COMPARABLE (version differences are warnings only).",
                 "The warnings are recorded in meta.json / summary.json (kit_integrity, warnings)."]
    else:
        lines = [bar, f"WARNING [kit check, {stage}]: this run is NOT COMPARABLE with other team results.",
                 "The run continues. The reason is recorded in meta.json / summary.json (kit_integrity, comparable).",
                 "Fix: restore the kit files or drop the debug options."]
    if record.get("error"):
        lines.append(f"  check failed: {record['error']}")
    if record.get("modified_files"):
        lines.append("  Protected files changed (NOT COMPARABLE):")
        lines += [f"    - {rel}" for rel in record["modified_files"][:30]]
        if len(record["modified_files"]) > 30:
            lines.append(f"    ... and {len(record['modified_files']) - 30} more")
    if record.get("nonstandard_options"):
        lines.append("  Non-standard run options (NOT COMPARABLE):")
        lines += [f"    - {opt}" for opt in record["nonstandard_options"]]
    if record.get("incomplete_submission"):
        lines.append(f"  {record['incomplete_submission']} (NOT COMPARABLE)")
    if record.get("version_diffs"):
        lines.append("  Library versions differ from the reference (warning only, still comparable):")
        lines += [f"    - {version_warning(name, d).removeprefix('library version: ')}"
                  for name, d in record["version_diffs"].items()]
    if record.get("check_seconds") is not None:
        lines.append(f"  (check took {record['check_seconds']:.2f} s)")
    lines.append(bar)
    print("\n".join(lines), flush=True)


def merge(*records: dict | None) -> dict | None:
    """Combine records (e.g. embed stage + eval stage) into one; None when nothing was checked."""
    records = [r for r in records if r]
    if not records:
        return None
    out = {"checked": all(r.get("checked") for r in records), "ok": all(r.get("ok") for r in records),
           "kit_version": next((r.get("kit_version") for r in records if r.get("kit_version")), None),
           "modified_files": [], "nonstandard_options": [], "version_diffs": {},
           "stages": [r.get("stage") for r in records],
           "check_seconds": round(sum(r.get("check_seconds") or 0 for r in records), 2)}
    for r in records:
        prefix = f"{r.get('stage')}: " if len(records) > 1 else ""
        out["modified_files"] += [m for m in r.get("modified_files", []) if m not in out["modified_files"]]
        out["nonstandard_options"] += [prefix + o for o in r.get("nonstandard_options", [])]
        out["version_diffs"].update(r.get("version_diffs") or {})
        if r.get("error"):
            out.setdefault("errors", []).append(r["error"])
        if r.get("incomplete_submission"):
            out["incomplete_submission"] = r["incomplete_submission"]
    out["comparable"] = is_comparable(out)
    out["warnings"] = warning_texts(out)
    return out


def comparable(record: dict | None):
    """True / False, or None when the kit was not checked (no manifest). Version differences do not count."""
    return None if record is None else is_comparable(record)
