"""Step 1 of 2: make the submission file and look at it on a local copy of the web leaderboard (kit v1.2).

Usage (from your clone of the team repo):
    python scripts/preview_result.py --run_dir runs/<name> [--method TEXT] [--note TEXT] [--run_id NAME] [--replace]
                                     [--github LOGIN] [--port 8000] [--no_serve]

Writes  submissions/<GitHub 아이디>/<run_id>.json (same file as submit_result.py makes) and _local/ (index.html + data/,
        all submission files in this clone). Then serves _local/ at http://localhost:<port> until Ctrl+C
        (--no_serve: build only). Nothing is committed or pushed; nobody else sees it.
Run it again to change the file (e.g. a new --method): a file that is not in git yet is overwritten.
Step 2 (upload): python scripts/upload_result.py <run_id>

한국어 요약: 1단계. 제출 파일을 만들고 내 컴퓨터에서만 리더보드 화면으로 본다. git 은 건드리지 않는다.
올리기는 2단계 upload_result.py 로 따로 한다.
이 파일은 보호된 파일이다. 고치지 않는다.
"""
from __future__ import annotations

import argparse
import functools
import http.server
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_result as sr  # noqa: E402 - same scripts/ folder, standard library only


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # no access log
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", type=Path, required=True, help="채점이 끝난 결과 폴더 (runs/<이름>)")
    ap.add_argument("--method", default=None, help="방법 이름 (기본: 제출 시각 YYYYMMDD-HHMMSS)")
    ap.add_argument("--note", default=None, help="짧은 공개 메모 (200자 이내, 경로 금지)")
    ap.add_argument("--run_id", default=None, help="파일 이름으로 쓸 실행 이름 (기본: 결과 폴더 이름)")
    ap.add_argument("--replace", action="store_true", help="이미 올린 같은 run_id 파일을 새 내용으로 바꾼다")
    ap.add_argument("--baseline", action="store_true", help="기준선 실행으로 표시한다")
    ap.add_argument("--github", default=None, help="내 GitHub 아이디 (기본: gh 로그인, git config github.user)")
    ap.add_argument("--repo", type=Path, default=None, help="팀 저장소 clone (기본: 이 키트가 든 저장소)")
    ap.add_argument("--port", type=int, default=8000, help="미리 보기 주소 http://localhost:<port> (기본 8000)")
    ap.add_argument("--no_serve", action="store_true", help="_local/ 만 만들고 서버는 띄우지 않는다")
    args = ap.parse_args(argv)

    fwd = ["--run_dir", str(args.run_dir)]
    for key in ("method", "note", "run_id", "github"):
        if getattr(args, key) is not None:
            fwd += [f"--{key}", getattr(args, key)]
    if args.repo is not None:
        fwd += ["--repo", str(args.repo)]
    for flag in ("replace", "baseline"):
        if getattr(args, flag):
            fwd.append(f"--{flag}")
    rc = sr.main(fwd, preview_only=True)
    if rc != 0:
        return rc

    local = sr.repo_root((args.repo or sr.KIT_ROOT).expanduser().resolve()) / "_local"
    run_id = args.run_id or args.run_dir.expanduser().resolve().name
    print(f"\n다음 단계 (올리기): python scripts/upload_result.py {run_id}")
    if args.no_serve:
        print(f"미리 보기 보기: python -m http.server {args.port} --directory {local}")
        return 0
    handler = functools.partial(_QuietHandler, directory=str(local))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        print(f"포트 {args.port} 를 쓸 수 없다 ({exc}). --port 로 다른 번호를 준다.", file=sys.stderr)
        return 2
    print(f"\n미리 보기: http://localhost:{args.port}   (끝내려면 Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n미리 보기를 끝냈다.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
