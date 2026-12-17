"""(Kit maintainers only) Write kit_manifest.json: SHA-256 of every protected file + reference versions.

Run it once on the reference copy of the kit, after the last change to a protected file:
    python scripts/make_kit_manifest.py
    python scripts/make_kit_manifest.py --kit_root /path/to/nist_bench_kit_v1 --versions_from runs/x/meta.json

Teammates do not run this. Regenerating the manifest after editing a protected file hides the edit
from the integrity check (scripts/kit_integrity.py), so the results would no longer be comparable.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import kit_integrity as ki

# Reference server versions (runs/c3_lpips_sp_all_256_a5000x4/meta.json "versions").
REFERENCE_VERSIONS = {
    "python": "3.10.22", "numpy": "2.2.6", "opencv": "5.1.0.95", "pillow": "12.3.0", "torch": "2.8.0+cu126",
    "torchvision": "0.23.0+cu126", "kornia": "0.8.2", "lpips": "0.1.4", "scikit_image": "0.25.2",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kit_root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--versions_from", type=Path, default=None,
                        help='a meta.json whose "versions" become the reference (default: built-in reference)')
    args = parser.parse_args()
    root = args.kit_root.resolve()

    versions = dict(REFERENCE_VERSIONS)
    if args.versions_from:
        meta = json.loads(args.versions_from.read_text(encoding="utf-8"))["versions"]
        versions = {name: meta.get(name) for name in REFERENCE_VERSIONS}

    start = time.perf_counter()
    files = ki.protected_files(root)
    hashes = ki.hash_files(root, files)
    manifest = {
        "kit_version": ki.KIT_VERSION,
        "kit_name": ki.KIT_NAME,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Integrity reference for scripts/kit_integrity.py. Do not edit or regenerate in a teammate copy.",
        "protected_patterns": list(ki.PROTECTED_PATTERNS),
        "reference_versions": versions,
        "spec_constants": ki.spec_constants(root),
        "files": hashes,
    }
    out = root / ki.MANIFEST_NAME
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    size = sum((root / rel).stat().st_size for rel in files) / 2 ** 20
    print(f"Wrote {out}: {len(files)} protected files ({size:.0f} MiB) hashed in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
