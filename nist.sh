#!/usr/bin/env bash
# NIST 내부 벤치: 평가부터 올리기까지 한 파일로.
#
#   ./nist.sh data                                  이미지 받기 (Hugging Face) + 확인
#   ./nist.sh check                                 환경 확인 (self_check)
#   ./nist.sh quick  <adapter> [ckpt|json]          빠른 확인 (3장, 공격 10개)
#   ./nist.sh eval   <tag> <adapter> [ckpt|json]    본 평가 → runs/<tag>/
#   ./nist.sh preview <tag> ["방법 이름"]            1단계: 내 컴퓨터에서만 미리 보기 (http://localhost:8000)
#   ./nist.sh upload <tag>                          2단계: 올리기
#   ./nist.sh hide|unhide|delete <tag>              숨기기 / 다시 보이기 / 지우기
#
# <adapter> = 파일:클래스 (예: ~/my_adapter.py:MyAdapter)
# 세 번째 값: 체크포인트 경로 → {"ckpt": "<경로>"}, 또는 '{...}' 로 시작하면 adapter_kwargs JSON 그대로
# 파이썬 지정: PYTHON=/path/to/python ./nist.sh ...
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python || command -v python3)}"

usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

kwargs() {  # $1 = ckpt path or JSON (optional)
  if [ -z "${1:-}" ]; then return; fi
  case "$1" in
    \{*) printf '%s' "$1" ;;
    *)   printf '{"ckpt": "%s"}' "$1" ;;
  esac
}

bench() {  # $1 tag, $2 adapter, $3 ckpt|json, rest = extra run_bench args
  local tag="$1" adapter="$2" kw; kw="$(kwargs "${3:-}")"; shift 3 || shift $#
  "$PY" scripts/run_bench.py --tag "$tag" --adapter "$adapter" ${kw:+--adapter_kwargs "$kw"} \
    --gpus auto --workers auto "$@"
}

need() { [ -n "${1:-}" ] || { echo "값이 빠졌다." >&2; usage 2; }; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  data)    "$PY" scripts/download_data.py && "$PY" scripts/self_check.py ;;
  check)   "$PY" scripts/self_check.py ;;
  quick)   need "${1:-}"; bench quick_check "$1" "${2:-}" --payload_lengths 256 --limit_imgs 3 --limit_settings 10 --max_gpus 1
           echo "결과: runs/quick_check/report.md (비교 대상 아님)" ;;
  eval)    need "${1:-}"; need "${2:-}"; bench "$1" "$2" "${3:-}" --mode main
           echo; echo "다음: ./nist.sh preview $1 \"방법 이름\"" ;;
  preview) need "${1:-}"; "$PY" scripts/preview_result.py --run_dir "runs/$1" ${2:+--method "$2"} ;;
  upload)  need "${1:-}"; "$PY" scripts/upload_result.py "$1" ;;
  hide|unhide|delete) need "${1:-}"; "$PY" scripts/upload_result.py "--$cmd" "$1" ;;
  help|-h|--help) usage ;;
  *) echo "모르는 명령: $cmd" >&2; usage 2 ;;
esac
