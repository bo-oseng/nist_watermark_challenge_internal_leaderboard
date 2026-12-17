"""Turn one scored run into a team submission file in this git repo (kit v1.2). Standard library only.

Usual flow (two steps): scripts/preview_result.py (file + local preview), then scripts/upload_result.py RUN_ID.
This script is the shared engine of both and still works on its own:
    python scripts/submit_result.py --run_dir runs/<name> --dry_run     # show only
    python scripts/submit_result.py --run_dir runs/<name>               # write the file + local preview (_local/), no git
    python scripts/submit_result.py --run_dir runs/<name> --push        # write + commit + pull --rebase + push
    python scripts/submit_result.py --hide RUN_ID [--no_push]    # leave it out of the leaderboard
    python scripts/submit_result.py --unhide RUN_ID [--no_push]  # show it again
    python scripts/submit_result.py --delete RUN_ID [--no_push]  # delete the file (git history keeps it)

GitHub login (the folder name), first one found: --github LOGIN, env NIST_BENCH_GITHUB, `gh api user --jq .login`
        (gh CLI installed and logged in), `git config github.user`. The source is printed.
Before a commit: `git config user.name` and `user.email` must be set (or GIT_AUTHOR_* and GIT_COMMITTER_* in the env).
        Missing login or identity: stop before any change and print the one-time setup commands (Korean).
Default (no --push): write the file and build a local copy of the web leaderboard in _local/ (data + index.html).
        Nothing is committed or pushed; nobody else sees it. View: python -m http.server 8000 --directory _local.
        A file left by a preview (not in git yet) is overwritten by the next run without --replace.
--push: also git add / commit / pull --rebase / push. --no_push: old option; for a submission it does nothing.

Reads   <run_dir>/summary.json (written by score.py; the source of truth), <run_dir>/meta.json,
        <run_dir>/per_setting.csv (worst main setting; A-H only when summary.json has no by_category),
        <run_dir>/inputs/instructions.xml.
Writes  submissions/<GitHub 아이디>/<run_id>.json in the git repo (default: the repo this kit is in; --repo DIR for
        another clone). Public fields only: numbers, run_id, method name, and the SHA-256 of summary.json.
        No GPU name, no paths, no notes. With --push, then runs git add / commit / pull --rebase / push.
        Push fails on GitHub auth: the local commit stays and a setup guide is printed.
        GitHub Actions checks the file and rebuilds the web leaderboard. Not comparable runs may be submitted too:
        they appear in the "전체 기록" list only, never in the ranking.
Default method name (no --method): the submit time in local time, YYYYMMDD-HHMMSS (e.g. 20261217-104512).
        Re-submitting the same run_id without --method keeps the method name already in the file.
--note TEXT: a short public note (<= 200 chars, no paths), e.g. how the run was derived.
--baseline: mark a reference run ("baseline": true, e.g. an untuned public release; web page badge "기준선").
--hide / --unhide / --delete RUN_ID: change one file in your own folder (submissions/<아이디>/RUN_ID.json) and make
        one git commit, then pull (rebase) and push (not with --no_push). --hide sets "visibility": "hidden" (the
        file stays, the leaderboard leaves it out); --unhide removes that key.

한국어 요약: 채점이 끝난 결과 폴더 하나를 submissions/<내 GitHub 아이디>/<run_id>.json 파일로 만든다.
기본은 로컬 미리 보기만 한다 (_local/ 에 웹 리더보드 사본, git 은 건드리지 않는다). --push 를 주면 commit, push 까지 한다.
GitHub 아이디는 --github, 환경 변수 NIST_BENCH_GITHUB, gh CLI 로그인, git config github.user 순서로 찾는다.
--hide / --unhide / --delete <run_id> 는 내 폴더의 파일 하나를 바꾸고 커밋, push 한다 (--no_push: 커밋만).
이 컴퓨터에서 push 가 안 되면 --push 없이 파일만 만들고, 그 파일 하나를 push 되는 다른 clone 의 같은 위치로 복사해서 올린다.
이 파일은 보호된 파일이다. 고치지 않는다.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

KIT_ROOT = Path(__file__).resolve().parents[1]
ENV_GITHUB = "NIST_BENCH_GITHUB"
TOOL = "submit_result.py kit 1.2 (git)"
CATEGORIES = ("A", "B", "C", "D", "E", "F", "G", "H")
LEVELS = ("clean", "L1", "L2", "L3", "ICIP", "diag", "ext")
GROUPS = CATEGORIES + LEVELS
MAX_METHOD = 120
MAX_TEXT = 300
# An absolute path (/x/y, ~/x/y, C:\x\y) inside a reason text: replaced, the file is public.
PATH_RE = re.compile(r"(?<![\w.])(?:~|[A-Za-z]:)?[/\\](?:[^\s,()'\"]+[/\\])+[^\s,()'\"]*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submissions as subs  # noqa: E402 - same scripts/ folder, standard library only

try:
    import kit_integrity as _ki  # same scripts/ folder; optional
except Exception:  # noqa: BLE001 - submit works without it
    _ki = None


class SubmitError(Exception):
    """A problem the user can fix. The message is shown as is (Korean)."""


# --------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------
def _num(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _mean(values) -> float | None:
    vals = [v for v in (_num(x) for x in values) if v is not None]
    return sum(vals) / len(vals) if vals else None


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _pct(v) -> str:
    v = _num(v)
    return "-" if v is None else f"{v * 100:.2f}%"


def _fix(v, digits: int = 4) -> str:
    v = _num(v)
    return "-" if v is None else f"{v:.{digits}f}"


def _clean_text(text: str, limit: int) -> str:
    return re.sub(r"[\x00-\x1f\x7f]", " ", str(text)).strip()[:limit]


# --------------------------------------------------------------------------------------------------
# reading the run
# --------------------------------------------------------------------------------------------------
def _expected_images(run_dir: Path, lengths: list[int]) -> int | None:
    """Distinct originals in the run's instructions.xml for the evaluated payload lengths."""
    if _ki is None:
        return None
    try:
        topics = _ki.instruction_topics(run_dir / "inputs" / "instructions.xml")
    except Exception:  # noqa: BLE001 - missing or unreadable: unknown
        return None
    images = {image for length, image in topics.values() if not lengths or length in lengths}
    return len(images) or None


def _groups_from_summary(summary: dict) -> dict:
    out = {}
    cats, levels = summary.get("by_category") or {}, summary.get("by_level") or {}
    for g in GROUPS:
        d = cats.get(g) if g in CATEGORIES else levels.get(g)
        if d:
            out[g] = {"tpr": _num(d.get("tpr_at_1pct_fpr")), "ber": _num(d.get("ber_detected"))}
    return out


def _groups_from_csv(path: Path) -> dict:
    """Fallback: per_setting.csv aggregated like score.py (setting -> attack mean -> category mean)."""
    if not path.is_file():
        return {}
    by_cat: dict = {}
    by_level: dict = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grp, cat, level = row.get("group"), row.get("cat"), row.get("level")
            vals = (_num(row.get("tpr_at_1pct_fpr")), _num(row.get("ber_detected")))
            if grp == "main" and cat in CATEGORIES:
                by_cat.setdefault(cat, {}).setdefault(row.get("attack_id"), []).append(vals)
                if level in LEVELS:
                    by_level.setdefault(level, []).append(vals)
            elif grp in ("clean", "diag", "ext"):
                by_level.setdefault(grp, []).append(vals)
    out = {}
    for cat, attacks in by_cat.items():
        att = [(_mean(v[0] for v in s), _mean(v[1] for v in s)) for s in attacks.values()]
        out[cat] = {"tpr": _mean(a[0] for a in att), "ber": _mean(a[1] for a in att)}
    for level, s in by_level.items():
        out[level] = {"tpr": _mean(v[0] for v in s), "ber": _mean(v[1] for v in s)}
    return {g: out[g] for g in GROUPS if g in out}


def _worst_from_csv(path: Path) -> tuple[dict | None, int | None]:
    """(lowest-TPR main setting {attack, name, level, tpr}, number of main settings with TPR < 90%) from per_setting.csv.
    Ties: the first row in the file. (None, None) when the file or the main rows are missing."""
    if not path.is_file():
        return None, None
    worst, n_low, n = None, 0, 0
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tpr = _num(row.get("tpr_at_1pct_fpr"))
            if row.get("group") != "main" or tpr is None:
                continue
            n += 1
            n_low += tpr < subs.TPR_LOW
            if worst is None or tpr < worst["tpr"]:
                worst = {"attack": _clean_text(row.get("attack_id") or row.get("setting_key") or "?", 20) or "?",
                         "name": _clean_text(row.get("attack_name") or "-", 80) or "-",
                         "level": _clean_text(row.get("level") or "-", 20) or "-", "tpr": tpr}
    return (worst, n_low) if n else (None, None)


def build_analysis(summary: dict, run_dir: Path, lengths: list[int]) -> dict:
    """The "analysis" object (see scripts/submissions.py). Only values score.py already wrote: summary.json
    overall_by_payload_length and fidelity, and per_setting.csv (group main)."""
    ov = summary.get("overall_main_AH_equal_weight") or {}
    by_len = summary.get("overall_by_payload_length") or ov.get("by_payload_length") or {}
    src = {"tpr": "tpr_at_1pct_fpr", "fpr": "fpr", "auc": "auc_roc", "brier": "brier"}
    by_payload = {}
    for pl in lengths:
        d = by_len.get(str(pl))
        if str(pl) in subs.ANALYSIS_LENGTHS and isinstance(d, dict):
            by_payload[str(pl)] = {k: _num(d.get(s)) for k, s in src.items()}
    fid_all = summary.get("fidelity") or {}
    fidelity = {t: {k: _num(fid_all[t].get(k)) for k in subs.ANALYSIS_FID_METRICS}
                for t in subs.ANALYSIS_IMAGE_TYPES if isinstance(fid_all.get(t), dict)}
    worst, n_low = _worst_from_csv(run_dir / "per_setting.csv")
    return {"by_payload": by_payload, "worst": worst, "n_below_90": n_low, "fidelity": fidelity}


def build_exact(summary: dict, run_dir: Path, lengths: list[int]) -> dict:
    """The "exact" object: exact message recovery by attack group (summary.json by_category / by_level
    exact_*_recovery) and the worst main setting + number of main settings below 50% (per_setting.csv).
    null for a length the run does not have."""
    lens = [L for L in subs.EXACT_LENGTHS if int(L) in lengths]
    cats, levels = summary.get("by_category") or {}, summary.get("by_level") or {}
    groups = {}
    for g in GROUPS:
        d = cats.get(g) if g in CATEGORIES else levels.get(g)
        if d:
            groups[g] = {L: _num(d.get(f"exact_{L}_recovery")) if L in lens else None for L in subs.EXACT_LENGTHS}
    worst = {L: None for L in subs.EXACT_LENGTHS}
    n_low = {L: None for L in subs.EXACT_LENGTHS}
    path = run_dir / "per_setting.csv"
    if path.is_file() and lens:
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("group") != "main":
                    continue
                for L in lens:
                    v = _num(row.get(f"exact_{L}_recovery"))
                    if v is None:
                        continue
                    n_low[L] = (n_low[L] or 0) + (v < subs.EXACT_LOW)
                    if worst[L] is None or v < worst[L]["value"]:
                        worst[L] = {"attack": _clean_text(row.get("attack_id") or row.get("setting_key") or "?", 20) or "?",
                                    "name": _clean_text(row.get("attack_name") or "-", 80) or "-",
                                    "level": _clean_text(row.get("level") or "-", 20) or "-", "value": v}
    return {"groups": groups, "worst": worst, "n_below_50": n_low}


def build_extra_metrics(summary: dict, lengths: list[int]) -> dict:
    """The "extra_metrics" object: exact message recovery from summary.json overall_main_AH_equal_weight
    (exact_64_recovery, exact_256_recovery; score.py already writes them). null for a length the run does not have."""
    ov = summary.get("overall_main_AH_equal_weight") or {}
    return {k: _num(ov.get(f"exact_{length}_recovery")) if int(length) in lengths else None
            for k, length in subs.EXTRA_METRICS.items()}


def comparability(summary: dict, meta: dict, run_dir: Path, n_images, n_expected) -> tuple[bool, list, list]:
    """(comparable, reasons it is not, extra notes). summary.json comes first; checks only add reasons."""
    reasons: list[str] = []
    notes: list[str] = []
    ki = summary.get("kit_integrity") or meta.get("kit_integrity")
    for w in summary.get("warnings") or []:
        if "NOT COMPARABLE" in str(w):
            reasons.append(str(w))
    if ki and _ki is not None:
        has_limit = any("--limit_imgs" in r for r in reasons)  # score.py already explains --limit_imgs
        reasons += [w for w in _ki.warning_texts(ki)
                    if "NOT COMPARABLE" in w and not (has_limit and "--limit_imgs" in w)]
    if ki:
        comparable = bool(_ki.is_comparable(ki)) if _ki is not None else bool(ki.get("comparable"))
    else:
        # Bench runs (made by the internal bench scripts, no kit_manifest.json): judge from options and spec.
        notes.append("kit 무결성 기록 없음 (bench 스크립트 실행). 옵션·이미지 수·spec으로 비교 가능 여부를 정했다")
        cli = meta.get("cli_args") if isinstance(meta.get("cli_args"), dict) else {}
        if meta.get("limit_imgs") or cli.get("limit_imgs"):
            reasons.append(f"--limit_imgs {meta.get('limit_imgs') or cli.get('limit_imgs')} (debug only)")
        if cli.get("limit_settings"):
            reasons.append(f"--limit_settings {cli.get('limit_settings')} (debug only)")
        if cli.get("skip_fidelity") or not (summary.get("fidelity_overall") or {}).get("psnr"):
            reasons.append("no fidelity numbers (--skip_fidelity)")
        if cli.get("skip_validator"):
            reasons.append("--skip_validator (official validator not run)")
        if summary.get("val_set") not in ("nist_bench",):
            reasons.append(f"val_set {summary.get('val_set')} (not nist_bench)")
        if summary.get("spec_version") not in ("NIST_eval_v1",):
            reasons.append(f"spec_version {summary.get('spec_version')}")
        comparable = True
    if summary.get("mode") not in ("main", "all"):
        reasons.append(f"mode {summary.get('mode')} (only main/all are compared)")
    cov = summary.get("image_coverage") or {}
    subset = bool(meta.get("limit_imgs")) or (_ki is not None and _ki.debug_subset(ki, meta.get("limit_imgs")))
    if cov.get("complete") is False and cov.get("message") and not subset:
        reasons.append(cov["message"])
    elif n_images is not None and n_expected and n_images < n_expected and not subset:
        reasons.append(f"incomplete submission: {n_images} of {n_expected} images")
    if summary.get("comparable") is False and not reasons:
        reasons.append("summary.json: comparable = false")
    seen, uniq = set(), []
    for r in reasons:
        key = PATH_RE.sub("<path>", r.replace(" (NOT COMPARABLE)", "")).strip()
        key = _clean_text(key, MAX_TEXT)
        if key not in seen:
            seen.add(key)
            uniq.append(key)
    return comparable and not uniq, uniq[:20], notes


def default_method() -> str:
    """Method name when --method is not given: the submit time, local time, YYYYMMDD-HHMMSS."""
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def build_submission(run_dir: Path, github: str, method: str | None, run_id: str | None) -> tuple[dict, list[str]]:
    """(submission dict in the file format of scripts/submissions.py, notes for the screen)."""
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise SubmitError(f"{summary_path} 가 없다. 먼저 채점한다: python scripts/score.py {run_dir}")
    raw = summary_path.read_bytes()
    try:
        summary = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SubmitError(f"{summary_path} 를 읽을 수 없다 ({exc}). 다시 채점한다: python scripts/score.py {run_dir}")
    if not summary.get("overall_main_AH_equal_weight"):
        raise SubmitError(f"{summary_path} 에 종합 점수(overall_main_AH_equal_weight)가 없다. "
                          "본 평가(main 공격)가 들어간 실행만 올릴 수 있다.")
    meta = summary.get("meta") or _read_json(run_dir / "meta.json")
    ki = summary.get("kit_integrity") or meta.get("kit_integrity") or {}
    ov = summary["overall_main_AH_equal_weight"]
    by_len = summary.get("overall_by_payload_length") or ov.get("by_payload_length") or {}
    lengths = sorted(int(x) for x in (meta.get("payload_lengths") or by_len.keys() or (0, 64, 256)))
    fid = summary.get("fidelity_overall") or {}
    n_images = summary.get("n_images", meta.get("n_images"))
    cov = summary.get("image_coverage") or {}
    n_expected = cov.get("n_images_expected") or _expected_images(run_dir, lengths)
    comparable, reasons, notes = comparability(summary, meta, run_dir, n_images, n_expected)
    adapter = meta.get("adapter_metadata") or {}
    model = _clean_text(summary.get("model") or adapter.get("model") or "", MAX_TEXT)
    run_id = run_id or run_dir.name
    if not subs.RUN_ID_RE.match(run_id):
        raise SubmitError(f"run_id {run_id!r} 는 파일 이름으로 쓸 수 없다 (영문·숫자·._- 만, 100자 이내). "
                          "--run_id <새 이름> 으로 정한다.")

    def plen(pl: int, key: str, fallback: str):
        d = by_len.get(str(pl)) or {}
        return _num(d.get(key) if key in d else ov.get(fallback))

    metrics = {
        "tpr": _num(ov.get("tpr_at_1pct_fpr")), "fpr": _num(ov.get("fpr")), "auc": _num(ov.get("auc_roc")),
        "tau": _num(summary.get("global_threshold_tau")), "brier": _num(ov.get("brier")), "mean_ber": None,
        "ber_64": plen(64, "ber_detected", "ber_64_detected") if 64 in lengths else None,
        "ber_256": plen(256, "ber_detected", "ber_256_detected") if 256 in lengths else None,
        "psnr": _num(fid.get("psnr")), "ssim": _num(fid.get("ssim")),
        "lpips": _num(fid.get("lpips")), "r_lpips": _num(fid.get("r_lpips")),
    }
    metrics["mean_ber"] = _mean(v for v in (metrics["ber_64"], metrics["ber_256"]) if v is not None)
    groups = _groups_from_summary(summary) or _groups_from_csv(run_dir / "per_setting.csv")
    data = {
        "schema": subs.SCHEMA,
        "github": github,
        "run_id": run_id,
        "method": _clean_text(method or "", MAX_METHOD) or default_method(),
        "model": model,
        "source": "kit" if ki else "bench",
        "kit_version": str(ki.get("kit_version") or "bench") if ki else "bench",
        "spec_version": str(summary.get("spec_version") or ""),
        "score_version": str(summary.get("score_version") or ""),
        "payloads": "/".join(str(x) for x in lengths),
        "mode": str(summary.get("mode") or meta.get("mode") or "unknown"),
        "val_set": str(summary.get("val_set") or meta.get("val_set") or "unknown")[:60],
        "n_images": int(n_images) if n_images is not None else None,
        "n_images_expected": int(n_expected) if n_expected else None,
        "n_settings": summary.get("n_settings_evaluated") if isinstance(summary.get("n_settings_evaluated"), int)
        else None,
        "comparable": bool(comparable),
        "not_comparable_reasons": reasons,
        "metrics": metrics,
        "groups": groups,
        "run_time_utc": str(summary.get("timestamp_utc") or meta.get("timestamp_utc") or "")[:40],
        "submitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary_sha256": hashlib.sha256(raw).hexdigest(),
        "submit_tool": TOOL,
        "analysis": build_analysis(summary, run_dir, lengths),
        "extra_metrics": build_extra_metrics(summary, lengths),
        "exact": build_exact(summary, run_dir, lengths),
    }
    return data, notes + [str(w) for w in summary.get("warnings") or [] if "NOT COMPARABLE" not in str(w)]


# --------------------------------------------------------------------------------------------------
# git
# --------------------------------------------------------------------------------------------------
def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    except FileNotFoundError:
        raise SubmitError("git 명령이 없다. git 을 설치하거나, 파일을 git 이 되는 컴퓨터의 clone 으로 복사해서 올린다.")
    if check and out.returncode != 0:
        tail = "\n".join((out.stderr or out.stdout).strip().splitlines()[-6:])
        raise SubmitError(f"git {' '.join(args)} 실패:\n{tail}")
    return out


REPO_SLUG = "bo-oseng/nist_watermark_challenge_internal_leaderboard"
SETUP_GUIDE = """처음 한 번만 이 컴퓨터에서 설정한다:
  1) GitHub 로그인 (권장. git push 인증도 같이 된다):
       gh auth login
     gh 가 없으면 GitHub 아이디만 적어 둔다:
       git config --global github.user <아이디>
  2) 커밋에 쓸 이름과 이메일:
       git config --global user.name "<이름>"
       git config --global user.email "<이메일>"
     이메일 대신 GitHub noreply 주소를 써도 된다: <아이디>@users.noreply.github.com
  확인: gh auth status   또는   git config github.user
  그다음 같은 명령을 다시 실행한다. 아이디만 이번에 줄 때: --github <아이디>"""
PUSH_AUTH_GUIDE = f"""GitHub 인증이 안 되어 올리지 못했다. 커밋은 이 컴퓨터에 남아 있다 (git log -1 로 확인).
  한 번만 설정한다:
       gh auth login            (HTTPS 를 고르면 git push 인증까지 된다)
     또는 SSH 키를 GitHub 에 등록하고 원격 주소를 SSH 로 바꾼다:
       git remote set-url origin git@github.com:{REPO_SLUG}.git
  설정한 뒤 같은 명령을 다시 실행하거나 git push 만 한다.
  이 컴퓨터에서 계속 안 되면: 제출 파일 하나를 push 되는 컴퓨터의 clone 에 같은 경로로 복사해서 거기서 올린다."""
AUTH_ERR_RE = re.compile(r"authentication failed|could not read (?:username|password)|terminal prompts disabled|"
                         r"permission denied|permission to .* denied|invalid username or password|publickey|"
                         r"repository not found|\b40[13]\b", re.I)


def _cmd_out(cmd: list[str], cwd: Path | None = None) -> str:
    """stdout of a helper command, '' when it is missing, fails or hangs."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def resolve_login(arg: str | None, repo_dir: Path | None) -> tuple[str, str]:
    """(GitHub login, where it came from); ('', '') when none. Order: --github, env, gh CLI, git config github.user."""
    cwd = repo_dir if repo_dir and repo_dir.is_dir() else None
    for value, source in ((lambda: arg or "", "--github"),
                          (lambda: os.environ.get(ENV_GITHUB, ""), f"환경 변수 {ENV_GITHUB}"),
                          (lambda: _cmd_out(["gh", "api", "user", "--jq", ".login"]), "gh CLI (gh api user)"),
                          (lambda: _cmd_out(["git", "config", "--get", "github.user"], cwd), "git config github.user")):
        login = value().strip().lstrip("@")
        if login:
            return login, source
    return "", ""


def missing_identity(repo: Path) -> list[str]:
    """git settings a commit needs that are not set: user.name / user.email (git config, or both GIT_* env vars)."""
    missing = []
    for key, envs in (("user.name", ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME")),
                      ("user.email", ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"))):
        if not (_cmd_out(["git", "-C", str(repo), "config", "--get", key])
                or all(os.environ.get(e, "").strip() for e in envs)):
            missing.append(f"git config {key}")
    return missing


def setup_error(missing: list[str]) -> SubmitError:
    return SubmitError("설정이 없어서 아무것도 바꾸지 않고 멈췄다. 없는 것: " + ", ".join(missing) + "\n" + SETUP_GUIDE)


def repo_root(start: Path) -> Path:
    out = git(start, "rev-parse", "--show-toplevel", check=False)
    if out.returncode != 0:
        raise SubmitError(f"{start} 는 git 저장소가 아니다. 팀 저장소를 git clone 한 폴더에서 실행하거나 "
                          "--repo <clone 폴더> 를 준다.")
    return Path(out.stdout.strip()).resolve()


def _same_except_time(a: dict, b: dict) -> bool:
    strip = lambda d: {k: v for k, v in d.items() if k != "submitted_utc"}  # noqa: E731
    return strip(a) == strip(b)


def print_preview(data: dict, rel: str) -> None:
    m = data["metrics"]
    print("[제출 내용]")
    print(f"  GitHub 아이디  {data['github']}")
    print(f"  파일           {rel}")
    print(f"  방법 이름      {data['method']}   (run_id {data['run_id']}, kit {data['kit_version']}, {data['source']})")
    print(f"  비트 조합      {data['payloads']}   모드 {data['mode']}   이미지 {data['n_images']}"
          f"{'/' + str(data['n_images_expected']) if data['n_images_expected'] else ''}")
    print(f"  TPR@1%FPR {_pct(m['tpr'])}  FPR {_pct(m['fpr'])}  AUC {_fix(m['auc'])}  Brier {_fix(m['brier'])}  "
          f"τ {_fix(m['tau'], 8)}")
    print(f"  BER 64/256 {_pct(m['ber_64'])} / {_pct(m['ber_256'])}")
    print(f"  PSNR {_fix(m['psnr'], 2)} dB  SSIM {_fix(m['ssim'])}  LPIPS {_fix(m['lpips'], 5)}  "
          f"R-LPIPS {_fix(m['r_lpips'], 5)}")
    if data.get("note"):
        print(f"  메모           {data['note']}")
    if data.get("baseline"):
        print("  기준선         예 (웹에 「기준선」 배지, 순위에는 들어가고 시상대에서는 빠진다)")
    if data["comparable"]:
        print("  비교 가능      예 (웹 리더보드 순위에 들어간다)")
    else:
        print("  비교 가능      아니오 (웹 리더보드의 '전체 기록'에만 보인다. 순위에는 안 들어간다)")
        for reason in data["not_comparable_reasons"]:
            print(f"    - {reason}")


def _run_git_steps(cmds: list[list[str]]) -> None:
    for c in cmds:
        print("$ " + _shell(c), flush=True)
        out = git(Path(c[2]), *c[3:], check=False)
        if out.returncode != 0:
            tail = "\n".join((out.stderr or out.stdout).strip().splitlines()[-8:])
            if c[3] in ("pull", "push") and AUTH_ERR_RE.search(out.stderr or out.stdout or ""):
                raise SubmitError(f"{' '.join(c[3:5])} 가 실패했다:\n{tail}\n{PUSH_AUTH_GUIDE}")
            raise SubmitError(
                f"{' '.join(c[3:5])} 가 실패했다:\n{tail}\n"
                "  - 인증 오류이면: 이 컴퓨터의 GitHub 로그인(https 토큰 또는 ssh 키)을 확인한다. 안 되면 파일 하나를 "
                "push 되는 컴퓨터의 clone 에 같은 경로로 복사해서 거기서 올린다.\n"
                "  - 'user.name' 오류이면: git config --global user.name / user.email 을 정한다.\n"
                "  - 이미 커밋은 됐을 수 있다. git status, git log -1 로 확인하고 git push 만 다시 한다.")


def manage(repo: Path, login: str, action: str, run_id: str, push: bool, dry_run: bool) -> int:
    """--hide / --unhide / --delete RUN_ID on submissions/<login>/RUN_ID.json: one commit, then push (not --no_push)."""
    if not subs.RUN_ID_RE.match(run_id):
        raise SubmitError(f"run_id {run_id!r} 형식이 아니다 (영문·숫자·._- 만, 100자 이내). 파일 이름에서 .json 을 뺀 것.")
    rel = f"{subs.SUBMISSIONS_DIR}/{login}/{run_id}.json"
    target = repo / rel
    if not target.is_file():
        mine = sorted(p.stem for p in (repo / subs.SUBMISSIONS_DIR / login).glob("*.json"))
        raise SubmitError(f"{rel} 가 없다. 내 제출 파일: {', '.join(mine) if mine else '(없음)'}. "
                          "다른 사람의 파일은 바꿀 수 없다 (--github 는 내 아이디).")
    data, problems = subs.load_submission(target)
    if problems:
        raise SubmitError(f"{rel}: " + "; ".join(problems))
    if action == "delete":
        message, new_text = f"delete: {login}/{run_id}", None
    else:
        new = dict(data)
        if action == "hide":
            new["visibility"] = "hidden"
        else:
            new.pop("visibility", None)
        if new == data:
            print(f"{rel} 는 이미 {'숨겨져' if action == 'hide' else '보이게 되어'} 있다. 바꾸지 않았다.")
            return 0
        problems = subs.validate_submission(new, rel)
        if problems:
            raise SubmitError("제출 파일 검사에 걸렸다:\n" + "\n".join(f"  - {p}" for p in problems))
        message, new_text = f"{action}: {login}/{run_id}", subs.dumps(new)
    word = {"hide": "숨긴다 (리더보드에서 뺀다, 파일은 남는다)", "unhide": "다시 보이게 한다",
            "delete": "지운다 (git 기록에는 남는다)"}[action]
    print(f"{rel} 를 {word}")
    if dry_run:
        print("[dry_run] 아무것도 바꾸지 않았다.")
        return 0
    missing = missing_identity(repo)
    if missing:
        raise setup_error(missing)
    tracked = git(repo, "ls-files", "--error-unmatch", "--", rel, check=False).returncode == 0
    if new_text is None:
        if tracked:
            git(repo, "rm", "-q", "--", rel)
        else:
            target.unlink()
            print(f"지웠다: {target} (git 에 아직 없던 파일이라 커밋할 것이 없다)")
            return 0
    else:
        target.write_text(new_text, encoding="utf-8", newline="\n")
        git(repo, "add", "--", rel)
    cmds = [["git", "-C", str(repo), "commit", "-m", message, "--", rel],
            ["git", "-C", str(repo), "pull", "--rebase", "--autostash"],
            ["git", "-C", str(repo), "push"]]
    _run_git_steps(cmds[:1])
    if not push:
        print("\n커밋했다 (--no_push). 올리려면: " + " && ".join(_shell(c) for c in cmds[1:])
              + "   (또는 --no_push 없이 다시 실행한다)")
        return 0
    _run_git_steps(cmds[1:])
    print("\n올렸다. 몇 분 뒤 웹 리더보드에 반영된다.")
    return 0


def build_preview(repo: Path) -> Path:
    """Local copy of the web leaderboard: <repo>/_local/index.html + data/ (all submission files in this clone)."""
    out = repo / "_local"
    if subs.main(["--root", str(repo), "build", "--out", str(out / "data")]) != 0:
        raise SubmitError("로컬 미리 보기를 만들지 못했다 (위 오류를 본다). 제출 파일은 이미 써 두었다.")
    shutil.copyfile(repo / "site" / "index.html", out / "index.html")
    return out


def push_commands(repo: Path, rel: str, message: str) -> list[list[str]]:
    return [["git", "-C", str(repo), "add", "--", rel],
            ["git", "-C", str(repo), "commit", "-m", message, "--", rel],
            ["git", "-C", str(repo), "pull", "--rebase", "--autostash"],
            ["git", "-C", str(repo), "push"]]


def _shell(cmd: list[str]) -> str:
    return " ".join(c if re.match(r"^[\w@%+=:,./-]+$", c) else "'" + c.replace("'", "'\"'\"'") + "'" for c in cmd)


def main(argv: list[str] | None = None, preview_only: bool = False) -> int:
    """preview_only (used by preview_result.py): never push, and leave the next-step text to the caller."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", type=Path, default=None, help="채점이 끝난 결과 폴더 (runs/<이름>). 제출할 때 꼭 준다")
    ap.add_argument("--github", default=None,
                    help=f"내 GitHub 아이디 (폴더 이름이 된다). 없으면 환경 변수 {ENV_GITHUB}, gh CLI 로그인, "
                         "git config github.user 순서로 찾는다")
    ap.add_argument("--method", default=None,
                    help=f"방법 이름, {MAX_METHOD}자 이내 (기본: 제출 시각 YYYYMMDD-HHMMSS, 예: 20261217-104512)")
    ap.add_argument("--note", default=None, help="짧은 공개 메모 (200자 이내, 경로 금지). 예: 어떻게 만든 실행인지")
    ap.add_argument("--baseline", action="store_true",
                    help='기준선(참고용) 실행으로 표시한다 ("baseline": true, 웹에 「기준선」 배지, 시상대에서 빠진다)')
    ap.add_argument("--run_id", default=None, help="파일 이름으로 쓸 실행 이름 (기본: 결과 폴더 이름)")
    ap.add_argument("--repo", type=Path, default=None, help="파일을 쓸 팀 저장소 clone (기본: 이 키트가 든 저장소)")
    ap.add_argument("--replace", action="store_true", help="같은 run_id 의 내 제출 파일을 새 내용으로 바꾼다")
    ap.add_argument("--push", action="store_true",
                    help="제출: 파일을 쓰고 commit + push 까지 한다 (없으면 로컬 미리 보기만 한다)")
    ap.add_argument("--no_push", action="store_true",
                    help="--hide 등: 커밋만 하고 push 는 안 한다. 제출에는 예전 옵션 (기본이 이미 올리지 않는 것)")
    ap.add_argument("--dry_run", action="store_true", help="파일 내용만 보여 주고 아무것도 쓰지 않는다")
    act = ap.add_mutually_exclusive_group()
    act.add_argument("--hide", metavar="RUN_ID", help="내 제출 하나를 리더보드에서 숨긴다 (파일은 남는다). 커밋 1개")
    act.add_argument("--unhide", metavar="RUN_ID", help="숨긴 내 제출을 다시 보이게 한다. 커밋 1개")
    act.add_argument("--delete", metavar="RUN_ID", help="내 제출 파일을 지운다 (git 기록에는 남는다). 커밋 1개")
    args = ap.parse_args(argv)
    action = next(((a, getattr(args, a)) for a in ("hide", "unhide", "delete") if getattr(args, a)), None)
    if action and (args.run_dir or args.method or args.run_id or args.replace or args.baseline or args.note):
        ap.error("--hide / --unhide / --delete 에는 --github, --repo, --no_push, --dry_run 만 같이 쓴다")
    if not action and args.run_dir is None:
        ap.error("--run_dir 가 필요하다 (또는 --hide / --unhide / --delete RUN_ID)")
    if args.push and args.no_push:
        ap.error("--push 와 --no_push 는 같이 쓰지 않는다")
    push = (not args.no_push) if action else args.push
    if preview_only and (action or push):
        ap.error("preview_only: 제출 파일과 미리 보기만 만든다")

    repo_dir = (args.repo or KIT_ROOT).expanduser().resolve()
    login, source = resolve_login(args.github, repo_dir)
    try:
        if not login:
            raise SubmitError(f"GitHub 아이디가 없다 (--github, 환경 변수 {ENV_GITHUB}, gh CLI 로그인, "
                              "git config github.user 에서 못 찾았다). 아무것도 바꾸지 않았다.\n" + SETUP_GUIDE)
        if not subs.GH_LOGIN_RE.match(login):
            raise SubmitError(f"{login!r} ({source}) 는 GitHub 아이디 형식이 아니다 (영문·숫자·하이픈, 39자 이내). "
                              "github.com/<아이디> 의 <아이디> 를 그대로 쓴다.")
        print(f"GitHub 아이디: {login}   (찾은 곳: {source})")
        if action:
            repo = repo_root(repo_dir)
            return manage(repo, login, action[0], action[1].strip().removesuffix(".json"), push, args.dry_run)
        repo = None
        if not args.dry_run:   # check git before anything is written
            repo = repo_root(repo_dir)
            missing = missing_identity(repo) if push else []
            if missing:
                raise setup_error(missing)
        run_dir = args.run_dir.expanduser().resolve()
        if not run_dir.is_dir():
            raise SubmitError(f"결과 폴더가 없다: {run_dir}")
        if args.method and len(args.method) > MAX_METHOD:
            raise SubmitError(f"--method 가 너무 길다 ({len(args.method)}자, 최대 {MAX_METHOD}자).")
        data, notes = build_submission(run_dir, login, args.method, args.run_id)
        if args.baseline:
            data["baseline"] = True
        if args.note is not None:
            note = _clean_text(args.note, 10 ** 6)
            if not note or len(note) > subs.MAX_NOTE:
                raise SubmitError(f"--note 는 비어 있지 않고 {subs.MAX_NOTE}자 이내 ({len(note)}자).")
            if PATH_RE.search(note):
                raise SubmitError("--note 에 경로를 쓰지 않는다 (공개 저장소).")
            data["note"] = note
        rel = f"{subs.SUBMISSIONS_DIR}/{login}/{data['run_id']}.json"
        problems = subs.validate_submission(data, rel)
        if problems:
            raise SubmitError("제출 파일 검사에 걸렸다:\n" + "\n".join(f"  - {p}" for p in problems))
        print_preview(data, rel)
        for n in notes:
            print(f"  참고: {n}")
        if args.dry_run:
            print(subs.dumps(data), end="")
            print("[dry_run] 아무것도 쓰지 않았다.")
            return 0
        target = repo / rel
        if target.is_file():
            old, _ = subs.load_submission(target)
            if isinstance(old, dict) and "visibility" in old:   # re-submitting keeps hide / show as it was
                data["visibility"] = old["visibility"]
            if isinstance(old, dict) and not args.method and isinstance(old.get("method"), str):
                data["method"] = old["method"]                  # no --method: keep the name already given
            tracked = git(repo, "ls-files", "--error-unmatch", "--", rel, check=False).returncode == 0
            if isinstance(old, dict) and _same_except_time(old, data):
                print(f"이미 같은 내용의 파일이 있다: {target} (바꾸지 않았다)")
                data = old
            elif not tracked:   # left by a local preview, never committed: just write the new content
                target.write_text(subs.dumps(data), encoding="utf-8", newline="\n")
                print(f"바꿨다 (아직 올리지 않은 미리 보기 파일): {target}")
            elif not args.replace:
                raise SubmitError(f"{rel} 가 이미 있다 (내용이 다르다). 바꾸려면 --replace 를 준다. "
                                  "새 기록으로 남기려면 --run_id <다른 이름> 을 준다.")
            else:
                target.write_text(subs.dumps(data), encoding="utf-8", newline="\n")
                print(f"바꿨다: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(subs.dumps(data), encoding="utf-8", newline="\n")
            print(f"썼다: {target}")

        message = f"submit: {login}/{data['run_id']} (TPR {_pct(data['metrics']['tpr'])}, {data['payloads']})"
        cmds = push_commands(repo, rel, message)
        if not push:
            out = build_preview(repo)
            if preview_only:
                print(f"\n로컬 미리 보기를 만들었다: {out}. 아직 올리지 않았다 (다른 사람에게는 안 보인다).")
                return 0
            here = Path.cwd().resolve()
            shown = out.relative_to(here) if out.is_relative_to(here) else out
            print("\n로컬 미리 보기를 만들었다. 아직 올리지 않았다 (다른 사람에게는 안 보인다).")
            print(f"  보기:      python -m http.server 8000 --directory {_shell([str(shown)])}"
                  "   → 브라우저에서 http://localhost:8000")
            print("  올리기:    같은 명령에 --push 를 붙여 다시 실행한다")
            print(f"  안 올리기: {rel} 파일을 지운다")
            return 0
        status = git(repo, "status", "--porcelain", "--", rel).stdout.strip()
        if not status:
            print("커밋할 변경이 없다 (이미 커밋된 내용과 같다). push 만 한다.")
            cmds = [cmds[2], cmds[3]]
        _run_git_steps(cmds)
    except SubmitError as exc:
        print(f"제출 실패: {exc}", file=sys.stderr)
        return 2
    print("\n올렸다. GitHub Actions 가 파일을 검사하고 몇 분 안에 웹 리더보드를 다시 만든다.")
    print("  리더보드: https://bo-oseng.github.io/nist_watermark_challenge_internal_leaderboard/")
    print("  검사 결과: 저장소의 Actions 탭 (빨간 X 이면 그 로그에 이유가 있다)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
