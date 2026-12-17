"""Download the kit images (train/, val/) from the team Hugging Face dataset repo and check their MD5.

    pip install huggingface_hub
    python scripts/download_data.py --val_only        # val/ only: 200 images, about 580 MB (enough to evaluate)
    python scripts/download_data.py                   # val/ and train/ (train: 1,600 images, about 4.6 GB)
    python scripts/download_data.py --verify_only     # download nothing, only check the files already here

The dataset repo has val/ (200) and train/Camera_Capture (800) only; train/Synthetic (800) is not there. Full train:
nist_bench_images.tar from the repo owner, `tar -xf nist_bench_images.tar` in the kit root, then --verify_only.

Source: configs/data_source.json {"repo_id", "repo_type", "revision"} (--repo_id / --revision override it).
A private dataset repo needs a Hugging Face token: `hf auth login` once, or the environment variable HF_TOKEN.
Files go to <kit>/train/<category>/*.png and <kit>/val/<category>/*.png. Only PNG files under train/ and val/ are
downloaded; metadata.csv and METADATA.md stay as committed in git. Every image is checked against
manifests/train_manifest.csv / manifests/val_manifest.csv (MD5). Exit 0 = all requested images present and correct.

한국어 요약: 학습·평가 이미지를 Hugging Face 에서 받아 train/, val/ 에 넣고 MD5 를 확인한다.
평가만 할 때는 --val_only (약 580 MB). 이미 받은 파일은 다시 받지 않는다.
train 전체(train/Synthetic 포함)는 저장소 주인의 nist_bench_images.tar 를 키트 맨 위에서 tar -xf 로 풀고 --verify_only 로 확인한다.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parents[1]
CONFIG = KIT / "configs" / "data_source.json"
MANIFESTS = {"val": KIT / "manifests" / "val_manifest.csv", "train": KIT / "manifests" / "train_manifest.csv"}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_rows(split: str) -> list[dict]:
    with MANIFESTS[split].open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:  # rel_path comes from a committed file; still refuse anything outside the split folder
        rel = Path(row["rel_path"])
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] != split or rel.suffix.lower() != ".png":
            raise SystemExit(f"{MANIFESTS[split].name}: 이상한 rel_path {row['rel_path']!r}")
    return rows


def verify(split: str, quiet: bool = False) -> tuple[int, list[str], list[str]]:
    """(n ok, missing rel paths, bad-MD5 rel paths)."""
    ok, missing, bad = 0, [], []
    for row in manifest_rows(split):
        path = KIT / row["rel_path"]
        if not path.is_file():
            missing.append(row["rel_path"])
        elif md5(path) != row["md5"]:
            bad.append(row["rel_path"])
        else:
            ok += 1
    if not quiet:
        total = ok + len(missing) + len(bad)
        state = "OK" if not missing and not bad else "문제"
        print(f"[{split}] {state}: {ok}/{total} 장 MD5 일치, 없음 {len(missing)}, MD5 다름 {len(bad)}")
        for rel in bad[:10]:
            print(f"    MD5 다름: {rel}")
        if missing[:5]:
            print(f"    없음 (앞 5개): {', '.join(missing[:5])}")
    return ok, missing, bad


def load_source(args) -> dict:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.is_file() else {}
    src = {"repo_id": args.repo_id or cfg.get("repo_id") or "", "repo_type": cfg.get("repo_type") or "dataset",
           "revision": args.revision or cfg.get("revision") or "main"}
    if not src["repo_id"] or "PLACEHOLDER" in src["repo_id"].upper():
        raise SystemExit(
            "이미지 저장소가 아직 정해지지 않았다 (configs/data_source.json 의 repo_id 가 PLACEHOLDER).\n"
            "  - 키트 관리자가 Hugging Face 에 이미지를 올린 뒤 repo_id 를 채운다 (scripts/prepare_hf_upload.md).\n"
            "  - 저장소 이름을 이미 알면: python scripts/download_data.py --repo_id <owner>/<name> --val_only\n"
            "  - 그 전에는 키트 관리자에게 val/ 폴더를 직접 받아 같은 위치에 둔다. 그 뒤 --verify_only 로 확인한다.")
    return src


def download(src: dict, splits: list[str], workers: int) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("huggingface_hub 가 없다: pip install huggingface_hub")
    patterns = [f"{split}/*/*.png" for split in splits]
    print(f"받는 중: {src['repo_type']} {src['repo_id']} @ {src['revision']}  ({', '.join(patterns)})", flush=True)
    try:
        snapshot_download(repo_id=src["repo_id"], repo_type=src["repo_type"], revision=src["revision"],
                          allow_patterns=patterns, local_dir=str(KIT), max_workers=workers)
    except Exception as exc:  # noqa: BLE001 - show one clear line, not a traceback
        name = type(exc).__name__
        hint = ""
        if "Repository" in name or "401" in str(exc) or "403" in str(exc) or "404" in str(exc):
            hint = ("\n  - 비공개 저장소이면 `hf auth login` 을 한 번 하거나 환경 변수 HF_TOKEN 을 준다."
                    "\n  - repo_id 철자와 접근 권한(저장소 멤버 초대)을 확인한다.")
        raise SystemExit(f"내려받기 실패: {name}: {str(exc)[:400]}{hint}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_only", action="store_true", help="val/ 만 받는다 (평가에 필요한 200장, 약 580 MB)")
    ap.add_argument("--verify_only", action="store_true", help="받지 않고 이미 있는 파일의 MD5 만 확인한다")
    ap.add_argument("--repo_id", default=None, help="Hugging Face 데이터셋 저장소 (기본: configs/data_source.json)")
    ap.add_argument("--revision", default=None, help="브랜치, 태그 또는 커밋 (기본: configs/data_source.json)")
    ap.add_argument("--workers", type=int, default=8, help="동시 다운로드 수 (기본 8)")
    args = ap.parse_args()
    splits = ["val"] if args.val_only else ["val", "train"]

    if not args.verify_only:
        need = [s for s in splits if verify(s, quiet=True)[0] < len(manifest_rows(s))]
        if need:
            download(load_source(args), need, args.workers)
        else:
            print("요청한 이미지가 이미 모두 있다. 내려받지 않는다.")
    failed = False
    missing_by_split = {}
    for split in splits:
        _, missing, bad = verify(split)
        missing_by_split[split] = missing
        failed |= bool(missing or bad)
    if failed:
        train_missing = missing_by_split.get("train") or []
        if train_missing:
            folders: dict[str, int] = {}
            for rel in train_missing:
                folder = "/".join(Path(rel).parts[:2])
                folders[folder] = folders.get(folder, 0) + 1
            print(f"train 이미지 {len(train_missing)}장이 없다 ({', '.join(f'{k} {v}장' for k, v in sorted(folders.items()))}).\n"
                  "  Hugging Face 데이터셋에는 train 일부(train/Synthetic)가 없다. 다시 받아도 생기지 않는다.\n"
                  "  - 평가만 할 때는 train 이 필요 없다: python scripts/download_data.py --val_only\n"
                  "  - train 전체: 저장소 주인에게 nist_bench_images.tar 를 받아 이 clone 의 맨 위 폴더에서\n"
                  "    tar -xf nist_bench_images.tar 로 푼 뒤 python scripts/download_data.py --verify_only 로 확인한다.")
        if missing_by_split.get("val") or not train_missing:
            print("일부 이미지가 없거나 MD5 가 다르다. 다시 실행한다 (받은 파일은 건너뛴다). "
                  "MD5 가 다른 파일은 지우고 다시 받는다.")
        return 1
    print("완료. 다음: python scripts/self_check.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
