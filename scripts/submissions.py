"""Team submissions in git: check the files, check who changed them, build the leaderboard data. Standard library only.

    python scripts/submissions.py validate                    # every submissions/<login>/<run_id>.json
    python scripts/submissions.py validate FILE [FILE ...]    # only these files
    python scripts/submissions.py check-changes --base SHA --head SHA --actor LOGIN [--owner LOGIN]
    python scripts/submissions.py check-kit                   # kit_manifest.json == committed protected files
    python scripts/submissions.py build --out DIR             # DIR/leaderboard.json + DIR/results.csv
    python scripts/submissions.py build --out data --public_copy _site/submissions   # + copy of the public files

A submission is one JSON file written by scripts/submit_result.py:
    submissions/<GitHub 아이디>/<run_id>.json      schema "nist_bench_submission_v1"
Optional key "visibility": "public" (default) or "hidden". A hidden run stays in git but is left out of
leaderboard.json, results.csv, the public copy and the web page (scripts/submit_result.py --hide / --unhide).
Optional key "baseline": true marks a reference run (for example an untuned public release). It is ranked like any
other run; the web page shows a "기준선" badge and the podium skips it.
Optional key "note": a short public text (<= 200 chars), for example how a run was derived. Shown as a tooltip.
Optional keys "analysis" (per payload length numbers, the worst main setting, fidelity by image type),
"extra_metrics" (exact message recovery 64 / 256) and "exact" (exact recovery by attack group, worst setting), written by scripts/submit_result.py from summary.json and
per_setting.csv. They go to leaderboard.json runs[].analysis / runs[].extra_metrics (web tabs #analysis, #analysis-exact, leaderboard columns)
and to extra columns at the end of results.csv (after the official columns). Files without them stay valid.
mode "main" (clean + 157 main settings) and "all" (+ diag, ext) give the same headline numbers: score.py takes tau
from the clean+main negatives and the overall/A-H numbers from group "main" only. Both are comparable.
The GitHub Actions workflow (.github/workflows/pages.yml) runs validate, check-changes, check-kit and build, and
deploys the web leaderboard (site/index.html + the built data) to GitHub Pages. On a push to main the bot
(github-actions[bot]) also commits data/leaderboard.json and data/results.csv when they changed ("[skip ci]").

check-changes: every file added, changed or deleted under submissions/ between --base and --head must be in the
folder of --actor (case is ignored): add, change (for example hide) and delete own files. The --owner may change
any submission file. data/ belongs to the bot: a human push that changes data/ is rejected (the owner gets a
warning only).

한국어 요약: 제출 파일 검사, "자기 폴더만 바꿨는지" 검사, 웹 리더보드 데이터 만들기. 보호된 파일이다. 고치지 않는다.
"visibility": "hidden" 인 제출은 리더보드·CSV·웹에서 빠진다 (파일은 저장소에 남는다). data/ 는 봇만 고친다.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys

KIT_ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS_DIR = "submissions"
DATA_DIR = "data"                  # bot-owned: data/leaderboard.json, data/results.csv (committed by the workflow)
BOT_LOGIN = "github-actions[bot]"
VISIBILITY = ("public", "hidden")
SCHEMA = "nist_bench_submission_v1"
SITE_SCHEMA = "nist_bench_leaderboard_v1"
SPEC_VERSION = "NIST_eval_v1"
SCORE_VERSION = "score_v2"
OWNER_DEFAULT = "bo-oseng"
MAX_FILE_BYTES = 64 * 1024
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"   # git's empty tree: "everything is new"

GH_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
CATEGORIES = ("A", "B", "C", "D", "E", "F", "G", "H")
LEVELS = ("clean", "L1", "L2", "L3", "ICIP", "diag", "ext")
GROUPS = CATEGORIES + LEVELS
PAYLOAD_SETS = ("0", "64", "256", "0/64", "0/256", "64/256", "0/64/256")
COMPARABLE_MODES = ("main", "all")
COMPARABLE_KIT_VERSIONS = ("1.2", "bench")     # "bench" = the internal reference bench (same attacks and scoring)
ATTACK_GROUPS = (  # ATTACK_SPEC.md 2장
    ("A", "압축", "압축, 재인코딩"), ("B", "리사이즈", "리사이즈, 리샘플링"),
    ("C", "기하", "기하 (크롭, 작은 회전, 패딩)"), ("D", "광도", "광도 (밝기, 대비, 감마, 색 이동)"),
    ("E", "노이즈·필터", "노이즈, 필터"), ("F", "SNS 필터", "이미지 필터 (SNS 보정)"),
    ("G", "포맷", "포맷, 파이프라인 효과"), ("H", "다단계", "다단계 파이프라인"),
)
RANKING = "TPR@1%FPR 높은 순 → AUC 높은 순 → 평균 BER 낮은 순 → 최근 제출 순. 종합 점수 없음."

# --------------------------------------------------------------------------------------------------
# the file format
# --------------------------------------------------------------------------------------------------
TOP_KEYS = {
    "schema": str, "github": str, "run_id": str, "method": str, "model": str, "source": str,
    "kit_version": str, "spec_version": str, "score_version": str, "payloads": str, "mode": str, "val_set": str,
    "n_images": (int, type(None)), "n_images_expected": (int, type(None)), "n_settings": (int, type(None)),
    "comparable": bool, "not_comparable_reasons": list, "metrics": dict, "groups": dict,
    "run_time_utc": str, "submitted_utc": str, "summary_sha256": str, "submit_tool": str,
}
OPTIONAL_KEYS = {"visibility": str, "baseline": bool, "note": str,   # "public"|"hidden"; reference run; short text
                 "analysis": dict, "extra_metrics": dict,             # see ANALYSIS_KEYS, EXTRA_METRICS
                 "exact": dict}                                       # see EXACT_KEYS
MAX_NOTE = 200
# "extra_metrics": {"exact_64": 0~1 | null, "exact_256": 0~1 | null} (exact message recovery, summary.json
# overall_main_AH_equal_weight exact_*_recovery). Not an official metric: never in "metrics" or the main table.
# A length that is not in "payloads" must be null.
EXTRA_METRICS = {"exact_64": "64", "exact_256": "256"}
# "analysis": {"by_payload": {"0"|"64"|"256": {tpr, fpr, auc, brier}}, "worst": {attack, name, level, tpr} | null,
#              "n_below_90": int | null, "fidelity": {"Camera_Capture"|"Synthetic": {psnr, ssim, lpips, r_lpips}}}
# All numbers may be null. by_payload lengths must be in "payloads".
ANALYSIS_KEYS = ("by_payload", "worst", "n_below_90", "fidelity")
ANALYSIS_LENGTHS = ("0", "64", "256")
ANALYSIS_LEN_METRICS = ("tpr", "fpr", "auc", "brier")                # all 0~1
ANALYSIS_IMAGE_TYPES = ("Camera_Capture", "Synthetic")
ANALYSIS_FID_METRICS = ("psnr", "ssim", "lpips", "r_lpips")          # ranges = METRICS
WORST_TEXT = {"attack": 20, "name": 80, "level": 20}                  # + "tpr" 0~1
TPR_LOW = 0.90                                                        # n_below_90: main settings with TPR < 90%
# "exact": exact message recovery by attack group and by main setting (web tabs #attacks-exact, #analysis-exact).
#   {"groups": {<GROUPS>: {"64": 0~1 | null, "256": 0~1 | null}},
#    "worst": {"64"|"256": {attack, name, level, value} | null}, "n_below_50": {"64"|"256": int | null}}
# Lengths not in "payloads" must be null. Not an official metric.
EXACT_KEYS = ("groups", "worst", "n_below_50")
EXACT_LENGTHS = ("64", "256")
EXACT_LOW = 0.50                                                      # n_below_50: main settings with exact < 50%
# metric: (low, high) allowed range; None = any finite number. These keys go to leaderboard.json and results.csv
# (NIST evaluation plan, Appendix A metrics, plus tau and the BER mean used for the ranking).
METRICS = {
    "tpr": (0, 1), "fpr": (0, 1), "auc": (0, 1), "tau": None, "brier": (0, 1), "mean_ber": (0, 1), "ber_64": (0, 1),
    "ber_256": (0, 1), "psnr": (0, 200), "ssim": (-1, 1), "lpips": (0, 10), "r_lpips": (0, 10),
}
# Files from the earlier submit_result.py have no "brier" (read as null) and have "exact_64"/"exact_256".
# Those files stay valid. The legacy keys are checked but never published (exact recovery is published only from
# "extra_metrics").
OPTIONAL_METRICS = ("brier",)
LEGACY_METRICS = {"exact_64": (0, 1), "exact_256": (0, 1)}
TEXT_LIMITS = {"method": 120, "model": 300, "source": 10, "kit_version": 20, "spec_version": 40,
               "score_version": 40, "mode": 20, "val_set": 60, "run_time_utc": 40, "submitted_utc": 40,
               "submit_tool": 60}


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _iso_ok(text: str) -> bool:
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _num_check(errs: list[str], where: str, v, rng) -> None:
    """null or a finite number in rng (None = any finite number)."""
    if v is None:
        return
    if not _is_num(v):
        errs.append(f"{where}: 숫자 또는 null")
    elif rng and not rng[0] <= v <= rng[1]:
        errs.append(f"{where}: {rng[0]}~{rng[1]} 밖 ({v})")


def validate_analysis(a, payloads: str | None = None) -> list[str]:
    """Problems of the optional "analysis" object (empty list = OK)."""
    if set(a) != set(ANALYSIS_KEYS):
        return [f"analysis: 키는 {', '.join(ANALYSIS_KEYS)}"]
    errs: list[str] = []
    bp = a["by_payload"]
    lengths = payloads.split("/") if payloads in PAYLOAD_SETS else list(ANALYSIS_LENGTHS)
    if not isinstance(bp, dict) or not set(bp) <= set(lengths):
        errs.append(f"analysis.by_payload: 객체, 키는 payloads 의 길이 ({', '.join(lengths)}) 중에서")
    else:
        for length, d in bp.items():
            if not isinstance(d, dict) or set(d) != set(ANALYSIS_LEN_METRICS):
                errs.append(f"analysis.by_payload.{length}: 키는 {', '.join(ANALYSIS_LEN_METRICS)}")
                continue
            for k in ANALYSIS_LEN_METRICS:
                _num_check(errs, f"analysis.by_payload.{length}.{k}", d[k], (0, 1))
    w = a["worst"]
    if w is not None:
        if not isinstance(w, dict) or set(w) != set(WORST_TEXT) | {"tpr"}:
            errs.append("analysis.worst: null 또는 {attack, name, level, tpr}")
        else:
            for k, limit in WORST_TEXT.items():
                v = w[k]
                if not isinstance(v, str) or not v.strip() or len(v) > limit or CONTROL_RE.search(v):
                    errs.append(f"analysis.worst.{k}: 비어 있지 않은 한 줄, {limit}자 이내")
            if w["tpr"] is None:
                errs.append("analysis.worst.tpr: 숫자")
            _num_check(errs, "analysis.worst.tpr", w["tpr"], (0, 1))
    n = a["n_below_90"]
    if n is not None and (not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 100000):
        errs.append("analysis.n_below_90: 0 이상의 정수 또는 null")
    fid = a["fidelity"]
    if not isinstance(fid, dict) or not set(fid) <= set(ANALYSIS_IMAGE_TYPES):
        errs.append(f"analysis.fidelity: 객체, 키는 {', '.join(ANALYSIS_IMAGE_TYPES)} 중에서")
    else:
        for t, d in fid.items():
            if not isinstance(d, dict) or set(d) != set(ANALYSIS_FID_METRICS):
                errs.append(f"analysis.fidelity.{t}: 키는 {', '.join(ANALYSIS_FID_METRICS)}")
                continue
            for k in ANALYSIS_FID_METRICS:
                _num_check(errs, f"analysis.fidelity.{t}.{k}", d[k], METRICS[k])
    return errs


def validate_extra_metrics(x, payloads: str | None = None) -> list[str]:
    """Problems of the optional "extra_metrics" object (empty list = OK)."""
    if set(x) != set(EXTRA_METRICS):
        return [f"extra_metrics: 키는 {', '.join(EXTRA_METRICS)}"]
    errs: list[str] = []
    lengths = payloads.split("/") if payloads in PAYLOAD_SETS else list(EXTRA_METRICS.values())
    for k, length in EXTRA_METRICS.items():
        _num_check(errs, f"extra_metrics.{k}", x[k], (0, 1))
        if x[k] is not None and length not in lengths:
            errs.append(f"extra_metrics.{k}: payloads 에 {length} 가 없으면 null")
    return errs


def validate_exact(x, payloads: str | None = None) -> list[str]:
    """Problems of the optional "exact" object (empty list = OK)."""
    if set(x) != set(EXACT_KEYS):
        return [f"exact: 키는 {', '.join(EXACT_KEYS)}"]
    errs: list[str] = []
    lengths = payloads.split("/") if payloads in PAYLOAD_SETS else list(EXACT_LENGTHS)

    def per_len(where: str, d, check) -> None:
        if not isinstance(d, dict) or set(d) != set(EXACT_LENGTHS):
            errs.append(f"{where}: 키는 {', '.join(EXACT_LENGTHS)}")
            return
        for length in EXACT_LENGTHS:
            check(f"{where}.{length}", d[length])
            if d[length] is not None and length not in lengths:
                errs.append(f"{where}.{length}: payloads 에 {length} 가 없으면 null")

    g = x["groups"]
    if not isinstance(g, dict) or not set(g) <= set(GROUPS):
        errs.append("exact.groups: 객체, 키는 공격 그룹 이름")
    else:
        for name, d in g.items():
            per_len(f"exact.groups.{name}", d, lambda w, v: _num_check(errs, w, v, (0, 1)))

    def worst(where: str, w) -> None:
        if w is None:
            return
        if not isinstance(w, dict) or set(w) != set(WORST_TEXT) | {"value"}:
            errs.append(f"{where}: null 또는 {{attack, name, level, value}}")
            return
        for k, limit in WORST_TEXT.items():
            if not isinstance(w[k], str) or not w[k].strip() or len(w[k]) > limit or CONTROL_RE.search(w[k]):
                errs.append(f"{where}.{k}: 비어 있지 않은 한 줄, {limit}자 이내")
        if not _is_num(w["value"]):
            errs.append(f"{where}.value: 숫자")
        _num_check(errs, f"{where}.value", w["value"], (0, 1))

    per_len("exact.worst", x["worst"], worst)

    def count(where: str, n) -> None:
        if n is not None and (not isinstance(n, int) or isinstance(n, bool) or n < 0):
            errs.append(f"{where}: 0 이상의 정수 또는 null")

    per_len("exact.n_below_50", x["n_below_50"], count)
    return errs


def validate_submission(data, rel_path: str | None = None) -> list[str]:
    """Problems of one submission (empty list = OK). rel_path 'submissions/<login>/<run_id>.json' adds name checks."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["JSON 최상위가 객체가 아니다"]
    missing = sorted(set(TOP_KEYS) - set(data))
    extra = sorted(set(data) - set(TOP_KEYS) - set(OPTIONAL_KEYS))
    if missing:
        errs.append(f"빠진 키: {', '.join(missing)}")
    if extra:
        errs.append(f"모르는 키: {', '.join(extra)}")
    for key, kind in {**TOP_KEYS, **OPTIONAL_KEYS}.items():
        if key not in data:
            continue
        v = data[key]
        good = isinstance(v, bool) if kind is bool else isinstance(v, kind) and not isinstance(v, bool)
        if not good:
            errs.append(f"{key}: 형식이 틀렸다 ({type(v).__name__})")
    if errs:
        return errs
    if data["schema"] != SCHEMA:
        errs.append(f"schema 가 {SCHEMA} 가 아니다")
    if "note" in data and (not data["note"].strip() or len(data["note"]) > MAX_NOTE or CONTROL_RE.search(data["note"])):
        errs.append(f"note: 비어 있지 않은 한 줄, {MAX_NOTE}자 이내")
    if "analysis" in data:
        errs += validate_analysis(data["analysis"], data["payloads"])
    if "extra_metrics" in data:
        errs += validate_extra_metrics(data["extra_metrics"], data["payloads"])
    if "exact" in data:
        errs += validate_exact(data["exact"], data["payloads"])
    if "visibility" in data and data["visibility"] not in VISIBILITY:
        errs.append(f"visibility: \"public\" 또는 \"hidden\" ({data['visibility']!r})")
    if not GH_LOGIN_RE.match(data["github"]):
        errs.append(f"github: GitHub 아이디 형식이 아니다: {data['github']!r}")
    if not RUN_ID_RE.match(data["run_id"]):
        errs.append(f"run_id: 영문·숫자·._- 만, 100자 이내: {data['run_id']!r}")
    for key, limit in TEXT_LIMITS.items():
        if len(data[key]) > limit:
            errs.append(f"{key}: {limit}자를 넘는다")
        if CONTROL_RE.search(data[key]):
            errs.append(f"{key}: 제어 문자가 들어 있다")
    if not data["method"].strip():
        errs.append("method: 비어 있다")
    if data["source"] not in ("kit", "bench"):
        errs.append("source: kit 또는 bench")
    if data["payloads"] not in PAYLOAD_SETS:
        errs.append(f"payloads: {', '.join(PAYLOAD_SETS)} 중 하나")
    for key in ("n_images", "n_images_expected", "n_settings"):
        if data[key] is not None and not 0 <= data[key] <= 100000:
            errs.append(f"{key}: 범위 밖")
    if not SHA256_RE.match(data["summary_sha256"]):
        errs.append("summary_sha256: 소문자 16진수 64자")
    if not _iso_ok(data["submitted_utc"]):
        errs.append("submitted_utc: ISO 8601 시각이 아니다")
    if data["run_time_utc"] and not _iso_ok(data["run_time_utc"]):
        errs.append("run_time_utc: ISO 8601 시각이 아니다")
    reasons = data["not_comparable_reasons"]
    if len(reasons) > 20 or not all(isinstance(r, str) and len(r) <= 300 and not CONTROL_RE.search(r)
                                    for r in reasons):
        errs.append("not_comparable_reasons: 문자열 20개 이내, 각 300자 이내")
    m = data["metrics"]
    keys_ok = set(METRICS) - set(OPTIONAL_METRICS) <= set(m) <= set(METRICS) | set(LEGACY_METRICS)
    if not keys_ok:
        errs.append(f"metrics: 키는 {', '.join(METRICS)} ({', '.join(OPTIONAL_METRICS)} 는 없어도 된다)")
    else:
        for key, rng in {**METRICS, **LEGACY_METRICS}.items():
            _num_check(errs, f"metrics.{key}", m.get(key), rng)
    g = data["groups"]
    bad_groups = sorted(set(g) - set(GROUPS))
    if bad_groups:
        errs.append(f"groups: 모르는 그룹 {', '.join(bad_groups)}")
    for name, d in g.items():
        if name in bad_groups:
            continue
        if not isinstance(d, dict) or set(d) != {"tpr", "ber"} or not all(
                v is None or (_is_num(v) and 0 <= v <= 1) for v in d.values()):
            errs.append(f"groups.{name}: {{\"tpr\": 0~1 또는 null, \"ber\": 0~1 또는 null}}")
    if data["comparable"]:
        why = []
        if reasons:
            why.append("not_comparable_reasons 가 비어 있지 않다")
        if data["mode"] not in COMPARABLE_MODES:
            why.append(f"mode {data['mode']} (main/all 만)")
        if data["val_set"] != "nist_bench":
            why.append(f"val_set {data['val_set']}")
        if data["spec_version"] != SPEC_VERSION:
            why.append(f"spec_version {data['spec_version']}")
        if data["kit_version"] not in COMPARABLE_KIT_VERSIONS:
            why.append(f"kit_version {data['kit_version']}")
        if data["n_images"] is None or (data["n_images_expected"] is not None
                                        and data["n_images"] < data["n_images_expected"]):
            why.append("이미지 수가 모자라다")
        if keys_ok and any(m[k] is None for k in ("tpr", "fpr", "auc", "psnr", "ssim")):
            why.append("tpr/fpr/auc/psnr/ssim 중 빈 값")
        if why:
            errs.append("comparable 이 true 인데 비교 가능 조건에 맞지 않는다: " + "; ".join(why))
    elif not reasons:
        errs.append("comparable 이 false 이면 not_comparable_reasons 에 이유를 적는다")
    if rel_path is not None:
        parts = Path(rel_path).as_posix().split("/")
        if len(parts) != 3 or parts[0] != SUBMISSIONS_DIR:
            errs.append("위치: submissions/<GitHub 아이디>/<run_id>.json 이어야 한다")
        else:
            if parts[1] != data["github"]:
                errs.append(f"폴더 이름 {parts[1]!r} 과 github {data['github']!r} 가 다르다")
            if parts[2] != data["run_id"] + ".json":
                errs.append(f"파일 이름 {parts[2]!r} 이 run_id + .json 이 아니다")
    return errs


def is_hidden(data: dict) -> bool:
    return data.get("visibility") == "hidden"


def load_submission(path: Path) -> tuple[dict | None, list[str]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, [f"읽을 수 없다: {exc}"]
    if len(raw) > MAX_FILE_BYTES:
        return None, [f"파일이 너무 크다 ({len(raw)} 바이트, 최대 {MAX_FILE_BYTES})"]
    try:
        return json.loads(raw.decode("utf-8")), []
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"JSON 이 아니다: {exc}"]


def dumps(data: dict) -> str:
    """The one file format (stable key order from the writer, UTF-8, LF, trailing newline)."""
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def all_files(root: Path) -> tuple[list[Path], list[str]]:
    """(submission files, problems with stray files) under root/submissions."""
    base = root / SUBMISSIONS_DIR
    files, errs = [], []
    if not base.is_dir():
        return files, errs
    for p in sorted(base.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(root).as_posix()
        depth = len(p.relative_to(base).parts)
        if depth == 1 and p.name in ("README.md", ".gitkeep"):
            continue
        if depth == 2 and p.suffix == ".json":
            files.append(p)
        else:
            errs.append(f"{rel}: submissions/<GitHub 아이디>/<run_id>.json 말고 다른 파일은 두지 않는다")
    return files, errs


def validate_tree(root: Path, only: list[Path] | None = None) -> tuple[list[dict], list[str]]:
    """(valid submissions with their path, problems). Folder names must be unique ignoring case."""
    files, errs = all_files(root)
    if only:
        files = [p.resolve() for p in only]
    seen_folders: dict[str, str] = {}
    out = []
    for p in files:
        try:
            rel = p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = None
        if rel is not None and rel.startswith(SUBMISSIONS_DIR + "/"):
            folder = rel.split("/")[1]
            other = seen_folders.setdefault(folder.lower(), folder)
            if other != folder:
                errs.append(f"{rel}: 폴더 {folder!r} 와 {other!r} 는 대소문자만 다르다. 하나로 합친다")
        data, problems = load_submission(p)
        if not problems:
            problems = validate_submission(data, rel)
        shown = rel or str(p)
        errs += [f"{shown}: {e}" for e in problems]
        if not problems:
            out.append({"path": rel or p.name, "data": data})
    return out, errs


# --------------------------------------------------------------------------------------------------
# who changed what (GitHub Actions)
# --------------------------------------------------------------------------------------------------
def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def changed_paths(root: Path, base: str, head: str, folder: str = SUBMISSIONS_DIR) -> list[str]:
    """Paths under folder/ that differ between base and head (added, changed, deleted; renames = both)."""
    if not base or set(base) == {"0"}:
        base = EMPTY_TREE
    else:
        try:
            _git(root, "cat-file", "-e", base + "^{commit}")
            merge_base = _git(root, "merge-base", base, head).strip()
            base = merge_base or base
        except subprocess.CalledProcessError:
            print(f"[check-changes] base {base[:12]} 를 찾지 못했다 (force push?). 모든 제출 파일을 새 것으로 본다")
            base = EMPTY_TREE
    out = _git(root, "diff", "--name-only", "--no-renames", "-z", base, head, "--", folder + "/")
    return [p for p in out.split("\0") if p]


def check_changes(root: Path, base: str, head: str, actor: str, owner: str) -> list[str]:
    paths = changed_paths(root, base, head)
    print(f"[check-changes] actor {actor}, {len(paths)} changed file(s) under {SUBMISSIONS_DIR}/")
    for p in paths:
        print(f"  {p}")
    errs = []
    if actor != BOT_LOGIN:
        data_paths = changed_paths(root, base, head, DATA_DIR)
        if data_paths and actor.lower() == owner.lower():
            print(f"[check-changes] 경고: {DATA_DIR}/ 는 봇이 만든다. 다음 빌드가 덮어쓴다: {', '.join(data_paths)}")
        else:
            errs += [f"{p}: {DATA_DIR}/ 는 봇(GitHub Actions)만 고친다. 이 변경을 빼고 다시 push 한다 "
                     f"(git checkout origin/main -- {DATA_DIR})" for p in data_paths]
    if actor.lower() == owner.lower():
        print(f"[check-changes] {actor} 는 저장소 주인이다: 모든 제출 파일을 바꿀 수 있다")
        return errs
    for p in paths:
        parts = p.split("/")
        if len(parts) < 3 or parts[1].lower() != actor.lower():
            errs.append(f"{p}: {actor} 는 submissions/{actor}/ 안의 파일만 바꿀 수 있다")
    return errs


# --------------------------------------------------------------------------------------------------
# kit manifest vs committed files
# --------------------------------------------------------------------------------------------------
def check_kit(root: Path) -> list[str]:
    """kit_manifest.json must match the protected files in the repo. val images are not in git: skipped if absent."""
    sys.path.insert(0, str(root / "scripts"))
    import kit_integrity as ki  # noqa: E402 - same folder, standard library only

    manifest = json.loads((root / ki.MANIFEST_NAME).read_text(encoding="utf-8"))
    expected = manifest["files"]
    errs = []
    for rel, digest in sorted(expected.items()):
        path = root / rel
        if not path.is_file():
            if rel.startswith("val/") and rel.endswith(".png"):
                continue
            errs.append(f"{rel}: kit_manifest.json 에 있는데 저장소에 없다")
        elif ki.sha256(path) != digest:
            errs.append(f"{rel}: kit_manifest.json 의 SHA-256 과 다르다 (보호된 파일을 고쳤으면 "
                        "python scripts/make_kit_manifest.py 로 다시 만든다, 관리자만)")
    for rel in sorted(set(ki.protected_files(root)) - set(expected)):
        if not rel.startswith("val/"):
            errs.append(f"{rel}: 보호된 위치에 있는데 kit_manifest.json 에 없다")
    if manifest.get("kit_version") != ki.KIT_VERSION:
        errs.append(f"kit_manifest.json kit_version {manifest.get('kit_version')} != {ki.KIT_VERSION}")
    return errs


# --------------------------------------------------------------------------------------------------
# leaderboard data
# --------------------------------------------------------------------------------------------------
def _site_run(item: dict) -> dict:
    d, m = item["data"], item["data"]["metrics"]
    run = {"member": d["github"], "run_id": d["run_id"], "method": d["method"], "payloads": d["payloads"],
           "mode": d["mode"], "n_images": d["n_images"], "kit_version": d["kit_version"],
           "spec_version": d["spec_version"], "submitted": d["submitted_utc"], "run_time_utc": d["run_time_utc"] or None,
           "file": item["path"]}
    if d.get("baseline") is True:
        run["baseline"] = True
    if d.get("note"):
        run["note"] = d["note"]
    run.update({k: m.get(k) for k in METRICS})
    run["groups"] = {g: d["groups"][g] for g in GROUPS if g in d["groups"]}
    for key in ("analysis", "extra_metrics", "exact"):
        if isinstance(d.get(key), dict):
            run[key] = d[key]
    return run


def _archive_row(item: dict) -> dict:
    d, m = item["data"], item["data"]["metrics"]
    return {"member": d["github"], "run_id": d["run_id"], "method": d["method"], "payloads": d["payloads"],
            "mode": d["mode"], "submitted": d["submitted_utc"], "comparable": d["comparable"],
            "reasons": d["not_comparable_reasons"][:5], "tpr": m["tpr"], "auc": m["auc"], "mean_ber": m["mean_ber"],
            "psnr": m["psnr"], "ssim": m["ssim"], "file": item["path"],
            **({"baseline": True} if d.get("baseline") is True else {}), **({"note": d["note"]} if d.get("note") else {})}


def _when(item: dict) -> float:
    try:
        return datetime.fromisoformat(item["data"]["submitted_utc"].replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def public_items(items: list[dict]) -> list[dict]:
    """Submissions shown on the leaderboard: everything except "visibility": "hidden"."""
    return [it for it in items if not is_hidden(it["data"])]


def build_data(items: list[dict], kit_version: str | None, repo: str | None = None) -> dict:
    items = sorted(public_items(items), key=lambda it: (-_when(it), it["path"]))
    comparable = [it for it in items if it["data"]["comparable"]]
    members: dict[str, dict] = {}
    for it in items:
        d = it["data"]
        e = members.setdefault(d["github"], {"name": d["github"], "n_runs": 0, "n_comparable": 0, "best_tpr": {},
                                             "last_submitted": d["submitted_utc"]})
        e["n_runs"] += 1
        if d["comparable"]:
            e["n_comparable"] += 1
            tpr = d["metrics"]["tpr"]
            if tpr is not None and tpr > e["best_tpr"].get(d["payloads"], -1):
                e["best_tpr"][d["payloads"]] = tpr
    data = {
        "ok": True, "schema": SITE_SCHEMA, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kit_version": kit_version, "spec_version": SPEC_VERSION, "score_version": SCORE_VERSION,
        "ranking": RANKING,
        "attack_groups": [{"key": k, "short": s, "name": n} for k, s, n in ATTACK_GROUPS],
        "members": sorted(members.values(), key=lambda e: e["name"].lower()),
        "runs": [_site_run(it) for it in comparable],
        "archive": [_archive_row(it) for it in items],
        "counts": {"total_runs": len(items), "comparable_runs": len(comparable),
                   "not_comparable_runs": len(items) - len(comparable)},
    }
    if repo and re.match(r"^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$", repo):
        data["repo"] = repo
    return data


# official columns first (order unchanged), then the extra columns: extra_metrics, then analysis (empty when absent)
OFFICIAL_CSV_COLUMNS = (["github", "run_id", "method", "payloads", "mode", "comparable", "baseline"] + list(METRICS)
                        + [f"tpr_{g}" for g in CATEGORIES] + ["n_images", "kit_version", "submitted_utc", "file"])
EXTRA_CSV_COLUMNS = (list(EXTRA_METRICS)
                     + [f"{k}_len{n}" for n in ANALYSIS_LENGTHS for k in ANALYSIS_LEN_METRICS]
                     + ["worst_attack", "worst_name", "worst_level", "worst_tpr", "n_below_90"]
                     + [f"{k}_{t.split('_')[0].lower()}" for t in ANALYSIS_IMAGE_TYPES for k in ANALYSIS_FID_METRICS])
CSV_COLUMNS = OFFICIAL_CSV_COLUMNS + EXTRA_CSV_COLUMNS


def _csv_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.6g}"
    text = str(v)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text   # spreadsheet formula guard


def _extra_row(d: dict) -> list:
    x = d.get("extra_metrics") if isinstance(d.get("extra_metrics"), dict) else {}
    a = d.get("analysis") if isinstance(d.get("analysis"), dict) else {}
    bp, fid, worst = a.get("by_payload") or {}, a.get("fidelity") or {}, a.get("worst") or {}
    row = [x.get(k) for k in EXTRA_METRICS]
    row += [(bp.get(n) or {}).get(k) for n in ANALYSIS_LENGTHS for k in ANALYSIS_LEN_METRICS]
    row += [worst.get("attack"), worst.get("name"), worst.get("level"), worst.get("tpr"), a.get("n_below_90")]
    row += [(fid.get(t) or {}).get(k) for t in ANALYSIS_IMAGE_TYPES for k in ANALYSIS_FID_METRICS]
    return row


def build_csv(items: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for it in sorted(public_items(items), key=lambda it: (-_when(it), it["path"])):
        d, m = it["data"], it["data"]["metrics"]
        row = [d["github"], d["run_id"], d["method"], d["payloads"], d["mode"], d["comparable"], d.get("baseline") is True]
        row += [m.get(k) for k in METRICS]
        row += [(d["groups"].get(g) or {}).get("tpr") for g in CATEGORIES]
        row += [d["n_images"], d["kit_version"], d["submitted_utc"], it["path"]]
        row += _extra_row(d)
        w.writerow([_csv_text(v) for v in row])
    return buf.getvalue()


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def _report(title: str, errs: list[str]) -> int:
    if errs:
        print(f"[{title}] 문제 {len(errs)}개:")
        for e in errs:
            print(f"  - {e}")
        return 1
    print(f"[{title}] OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=KIT_ROOT, help="저장소 루트 (기본: 이 키트)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="제출 파일 검사")
    v.add_argument("files", nargs="*", type=Path)
    c = sub.add_parser("check-changes", help="바뀐 제출 파일이 모두 actor 의 폴더 안인지 검사")
    c.add_argument("--base", required=True)
    c.add_argument("--head", required=True)
    c.add_argument("--actor", required=True)
    c.add_argument("--owner", default=OWNER_DEFAULT)
    sub.add_parser("check-kit", help="kit_manifest.json 과 보호된 파일이 맞는지 검사")
    b = sub.add_parser("build", help="leaderboard.json, results.csv 만들기")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--repo", default=None, help="owner/name (기본: 환경 변수 GITHUB_REPOSITORY)")
    b.add_argument("--public_copy", type=Path, default=None,
                   help="공개(hidden 아님) 제출 파일만 이 폴더에 <아이디>/<run_id>.json 으로 복사한다 (웹 사이트용)")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    if args.cmd == "validate":
        items, errs = validate_tree(root, args.files or None)
        print(f"[validate] 제출 파일 {len(items)}개 통과")
        return _report("validate", errs)
    if args.cmd == "check-changes":
        if args.actor != BOT_LOGIN and not GH_LOGIN_RE.match(args.actor):
            return _report("check-changes", [f"actor 가 GitHub 아이디 형식이 아니다: {args.actor!r}"])
        return _report("check-changes", check_changes(root, args.base, args.head, args.actor, args.owner))
    if args.cmd == "check-kit":
        return _report("check-kit", check_kit(root))
    if args.cmd == "build":
        import os

        items, errs = validate_tree(root)
        if errs:
            return _report("build", errs)
        try:
            kit_version = json.loads((root / "kit_manifest.json").read_text(encoding="utf-8")).get("kit_version")
        except (OSError, json.JSONDecodeError):
            kit_version = None
        data = build_data(items, kit_version, args.repo or os.environ.get("GITHUB_REPOSITORY"))
        args.out.mkdir(parents=True, exist_ok=True)
        lb_path = args.out / "leaderboard.json"
        # Same content as the file already there (the committed data/): keep its generated_at, so the bot commits
        # data/ only when something really changed. generated_at = when the content last changed.
        try:
            old = json.loads(lb_path.read_text(encoding="utf-8"))
            if isinstance(old, dict) and isinstance(old.get("generated_at"), str) and \
                    {k: v for k, v in old.items() if k != "generated_at"} == \
                    {k: v for k, v in data.items() if k != "generated_at"}:
                data["generated_at"] = old["generated_at"]
        except (OSError, json.JSONDecodeError):
            pass
        lb_path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        (args.out / "results.csv").write_text(build_csv(items), encoding="utf-8", newline="\n")
        n_hidden = len(items) - len(public_items(items))
        if args.public_copy is not None:
            import shutil

            for it in public_items(items):
                dest = args.public_copy / Path(it["path"]).relative_to(SUBMISSIONS_DIR)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if set(it["data"]["metrics"]) & set(LEGACY_METRICS):   # older file: copy without the legacy keys
                    d = dict(it["data"], metrics={k: v for k, v in it["data"]["metrics"].items()
                                                  if k not in LEGACY_METRICS})
                    dest.write_text(dumps(d), encoding="utf-8", newline="\n")
                else:
                    shutil.copyfile(root / it["path"], dest)
        print(f"[build] {args.out}: 제출 {data['counts']['total_runs']}개 "
              f"(비교 가능 {data['counts']['comparable_runs']}개), 제출자 {len(data['members'])}명"
              f"{f', 숨긴 제출 {n_hidden}개는 뺐다' if n_hidden else ''}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
