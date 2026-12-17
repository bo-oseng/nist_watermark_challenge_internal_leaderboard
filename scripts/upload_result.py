"""Step 2 of 2: upload a submission file made by preview_result.py, or hide / unhide / delete one (kit v1.2).

Usage (from your clone of the team repo):
    python scripts/upload_result.py RUN_ID            # git add / commit / pull --rebase / push of submissions/<login>/RUN_ID.json
    python scripts/upload_result.py --hide RUN_ID     # leave it out of the leaderboard (the file stays)
    python scripts/upload_result.py --unhide RUN_ID   # show it again
    python scripts/upload_result.py --delete RUN_ID   # delete the file (git history keeps it)
    options: --github LOGIN, --repo DIR, --dry_run

Only files in your own folder submissions/<GitHub 아이디>/. GitHub Actions checks the push and rebuilds the web
leaderboard in a few minutes. Missing GitHub setup: stop before any change and print the setup commands.

한국어 요약: 2단계. 1단계(preview_result.py)에서 만든 내 제출 파일을 GitHub 에 올린다. 숨기기 / 다시 보이기 / 삭제도 여기서 한다.
이 파일은 보호된 파일이다. 고치지 않는다.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_result as sr  # noqa: E402 - same scripts/ folder, standard library only

subs = sr.subs


def upload(repo: Path, login: str, run_id: str, dry_run: bool) -> int:
    if not subs.RUN_ID_RE.match(run_id):
        raise sr.SubmitError(f"run_id {run_id!r} 형식이 아니다. submissions/{login}/ 안의 파일 이름에서 .json 을 뺀 것.")
    rel = f"{subs.SUBMISSIONS_DIR}/{login}/{run_id}.json"
    target = repo / rel
    if not target.is_file():
        mine = sorted(p.stem for p in (repo / subs.SUBMISSIONS_DIR / login).glob("*.json"))
        raise sr.SubmitError(f"{rel} 가 없다. 먼저 1단계: python scripts/preview_result.py --run_dir runs/<이름>\n"
                             f"  내 제출 파일: {', '.join(mine) if mine else '(없음)'}")
    data, problems = subs.load_submission(target)
    if problems:
        raise sr.SubmitError(f"{rel}: " + "; ".join(problems))
    sr.print_preview(data, rel)
    if dry_run:
        print("[dry_run] 아무것도 올리지 않았다.")
        return 0
    missing = sr.missing_identity(repo)
    if missing:
        raise sr.setup_error(missing)
    message = f"submit: {login}/{run_id} (TPR {sr._pct(data['metrics']['tpr'])}, {data['payloads']})"
    cmds = sr.push_commands(repo, rel, message)
    if not sr.git(repo, "status", "--porcelain", "--", rel).stdout.strip():
        print("커밋할 변경이 없다 (이미 커밋된 내용과 같다). push 만 한다.")
        cmds = cmds[2:]
    sr._run_git_steps(cmds)
    print("\n올렸다. GitHub Actions 가 파일을 검사하고 몇 분 안에 웹 리더보드를 다시 만든다.")
    print(f"  리더보드: https://bo-oseng.github.io/{sr.REPO_SLUG.split('/')[1]}/")
    print("  검사 결과: 저장소의 Actions 탭 (빨간 X 이면 그 로그에 이유가 있다)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id", nargs="?", default=None, help="올릴 제출 (submissions/<아이디>/<run_id>.json)")
    act = ap.add_mutually_exclusive_group()
    act.add_argument("--hide", metavar="RUN_ID", help="리더보드에서 숨긴다 (파일은 남는다)")
    act.add_argument("--unhide", metavar="RUN_ID", help="숨긴 제출을 다시 보이게 한다")
    act.add_argument("--delete", metavar="RUN_ID", help="제출 파일을 지운다 (git 기록에는 남는다)")
    ap.add_argument("--github", default=None, help="내 GitHub 아이디 (기본: gh 로그인, git config github.user)")
    ap.add_argument("--repo", type=Path, default=None, help="팀 저장소 clone (기본: 이 키트가 든 저장소)")
    ap.add_argument("--dry_run", action="store_true", help="무엇을 할지만 보여 주고 아무것도 바꾸지 않는다")
    args = ap.parse_args(argv)
    action = next(((a, getattr(args, a)) for a in ("hide", "unhide", "delete") if getattr(args, a)), None)
    if bool(action) == bool(args.run_id):
        ap.error("RUN_ID 하나, 또는 --hide / --unhide / --delete RUN_ID 중 하나만 준다")

    repo_dir = (args.repo or sr.KIT_ROOT).expanduser().resolve()
    login, source = sr.resolve_login(args.github, repo_dir)
    try:
        if not login:
            raise sr.SubmitError("GitHub 아이디가 없다. 아무것도 바꾸지 않았다.\n" + sr.SETUP_GUIDE)
        if not subs.GH_LOGIN_RE.match(login):
            raise sr.SubmitError(f"{login!r} ({source}) 는 GitHub 아이디 형식이 아니다.")
        print(f"GitHub 아이디: {login}   (찾은 곳: {source})")
        repo = sr.repo_root(repo_dir)
        if action:
            return sr.manage(repo, login, action[0], action[1].strip().removesuffix(".json"), True, args.dry_run)
        return upload(repo, login, args.run_id.strip().removesuffix(".json"), args.dry_run)
    except sr.SubmitError as exc:
        print(f"올리기 실패: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
