"""Quick setup check for the team kit: packages, data, validator Python, GPU. Changes nothing.

    python scripts/self_check.py          # fast: counts files, checks a few MD5s
    python scripts/self_check.py --md5    # also checks the MD5 of all 200 val images (about 10 s)

Exit 0 when everything needed is present (warnings allowed), 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

KIT = Path(__file__).resolve().parents[1]
REFERENCE = {  # runs/c3_lpips_sp_all_256_a5000x4/meta.json "versions" on the reference server
    "torch": "2.8.0", "torchvision": "0.23.0", "numpy": "2.2.6", "pillow": "12.3.0",
    "opencv-python": "5.1.0.95", "kornia": "0.8.2", "lpips": "0.1.4", "scikit-image": "0.25.2",
    "scipy": "1.15.3",
}
# Import name of every third-party package the kit code imports (scipy: used by scikit-image).
IMPORT_NAME = {
    "torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "pillow": "PIL", "opencv-python": "cv2",
    "kornia": "kornia", "lpips": "lpips", "scikit-image": "skimage", "scipy": "scipy",
}
VALIDATOR_PYTHON_ENV = "NIST_VALIDATOR_PYTHON"  # same name as in embed_submission.py
problems: list[str] = []


def ok(text: str) -> None:
    print(f"  OK    {text}")


def warn(text: str) -> None:
    print(f"  WARN  {text}")


def fail(text: str) -> None:
    print(f"  FAIL  {text}")
    problems.append(text)


def installed(name: str) -> str | None:
    names = [name] + (["opencv-python-headless", "opencv-contrib-python"] if name == "opencv-python" else [])
    for candidate in names:
        try:
            return version(candidate)
        except PackageNotFoundError:
            continue
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--md5", action="store_true", help="check the MD5 of every val image")
    args = parser.parse_args()

    print(f"kit: {KIT}")
    print(f"python: {sys.executable} ({platform.python_version()})")
    if sys.version_info < (3, 10):
        fail("Python 3.10 or newer is needed")

    print("[packages]  (same versions as the reference server = same attack images; "
          "a version difference is a warning only)")
    for name, want in REFERENCE.items():
        have = installed(name)
        try:
            module = importlib.import_module(IMPORT_NAME[name])
        except Exception as exc:  # noqa: BLE001 - a broken install is a FAIL line, not a crash
            fail(f"{name}: import {IMPORT_NAME[name]} failed ({type(exc).__name__}: {exc}); "
                 f"pip install {name}=={want}")
            continue
        if have is None:  # e.g. cv2 built from source: no pip metadata
            have = getattr(module, "__version__", None)
        if have is not None and have.split("+")[0] == want:
            ok(f"{name} {have}")
        elif name in ("opencv-python", "pillow"):
            warn(f"{name} {have} (reference {want}). STRONG WARNING: it runs the JPEG/WebP/resize attacks, so "
                 "scores can shift a little. Still comparable (warning only)")
        elif name in ("torch", "torchvision"):
            warn(f"{name} {have} (reference {want}). Warning only. Expected on RTX 50 series (sm_120): "
                 "it needs a cu128 torch build")
        else:
            warn(f"{name} {have} (reference {want}); attack images may differ slightly (warning only)")

    print("[data]  (images are not in git: python scripts/download_data.py --val_only, or without --val_only "
          "for train/ too)")
    for split, expected in (("train", 1600), ("val", 200)):
        count = sum(1 for _ in (KIT / split).rglob("*.png"))
        if count == expected:
            ok(f"{split}/: {count} PNG")
        elif split == "train":
            warn(f"train/: {count} PNG (expected {expected}). Only needed for training, not for evaluation. "
                 "Get it with: python scripts/download_data.py")
        else:
            fail(f"val/: {count} PNG (expected {expected}). Needed for every evaluation. "
                 "Get it with: python scripts/download_data.py --val_only")
    with (KIT / "manifests/val_manifest.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    check = rows if args.md5 else rows[::50]
    present = [row for row in check if (KIT / row["rel_path"]).is_file()]
    bad = [row["filename"] for row in present
           if hashlib.md5((KIT / row["rel_path"]).read_bytes()).hexdigest() != row["md5"]]
    if not present:
        print("  SKIP  val MD5 (no val images yet)")
    else:
        (fail if bad else ok)(f"val MD5 {len(present) - len(bad)}/{len(present)} match"
                              + (f": bad {bad[:5]} (delete them and run scripts/download_data.py --val_only)"
                                 if bad else ""))
    for path in ("inputs/instructions.xml", "inputs/payloads_nist_bench.csv", "weights/rlpips_alex_linf_x0_x1.pth",
                 "configs/submission_validator.py", "nist_attacks.py"):
        (ok if (KIT / path).is_file() else fail)(path)

    print("[official validator: Python 3.12+ with PyYAML]")
    candidates = [os.environ.get(VALIDATOR_PYTHON_ENV), sys.executable if sys.version_info >= (3, 12) else None,
                  *(shutil.which(f"python3.{minor}") for minor in (12, 13, 14))]
    conda_base = Path(sys.executable).parent / "../../../bin/python"
    if conda_base.is_file():
        candidates.append(str(conda_base.resolve()))
    found = None
    for exe in [c for c in candidates if c]:
        try:
            out = subprocess.run([exe, "-c", "import sys, yaml; print(sys.version.split()[0])"],
                                 capture_output=True, text=True, timeout=60)
        except OSError:
            continue
        if out.returncode == 0 and tuple(map(int, out.stdout.strip().split(".")[:2])) >= (3, 12):
            found = (exe, out.stdout.strip())
            break
    if found:
        ok(f"{found[0]} (Python {found[1]}, PyYAML present)")
    else:
        warn(f"none found. Install Python 3.12+ with PyYAML and set {VALIDATOR_PYTHON_ENV}=/path/to/python, "
             "(embedding always runs it; eval --skip_validator is debug only and NOT comparable)")

    print("[GPU / fidelity]")
    try:
        import torch

        if torch.cuda.is_available():
            ok(f"CUDA {torch.version.cuda}, {torch.cuda.device_count()} visible GPU(s): {torch.cuda.get_device_name(0)}")
        else:
            warn("torch sees no CUDA GPU; the bench will be very slow on CPU")
        hub = Path(torch.hub.get_dir()) / "checkpoints"
        if any(hub.glob("alexnet-owt-*.pth")):
            ok(f"AlexNet weights for LPIPS cached in {hub}")
        else:
            warn(f"AlexNet weights for LPIPS not in {hub}; the first run downloads them "
                 "(no internet: copy that file, or use --skip_fidelity)")
    except ImportError:
        pass
    if shutil.which("nvidia-smi") is None:
        warn("nvidia-smi not found: --gpus auto falls back to one process on --device")
    else:
        ok("nvidia-smi found (--gpus auto works)")

    print("[example adapter, optional: scripts/adapters/examples/videoseal_pixelseal.py]")
    try:
        import videoseal  # noqa: F401

        print(f"  INFO  videoseal importable ({Path(videoseal.__file__).resolve().parent})")
    except Exception as exc:  # noqa: BLE001 - only an info line, never a failure
        print(f"  INFO  videoseal not importable ({type(exc).__name__}). Only the PixelSeal example needs it; "
              "see 디코더_작성_가이드.md 9장")

    print()
    if problems:
        print(f"self_check: {len(problems)} problem(s). Fix the FAIL lines above.")
        sys.exit(1)
    print("self_check: OK. Next: the dummy pipeline check in 사용법.md (2장).")


if __name__ == "__main__":
    main()
