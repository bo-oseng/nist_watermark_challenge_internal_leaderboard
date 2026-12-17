# AGENTS.md — rules for AI coding agents working in this kit

This repo is the team kit `nist_bench_kit_v1` (kit version 1.2, distributed by git), the team's shared NIST GenAI 2026 watermark benchmark,
plus the team submissions (`submissions/`) and the web leaderboard (`site/`, GitHub Pages).
Every teammate must get scores that can be compared with everyone else's.
Your job is to connect the user's own model to the kit. Do not change how the kit attacks, decodes or scores.

> 한국어 요약: 이 키트는 팀 공용 평가 도구다. 내 모델을 연결하는 일만 한다.
> 공격·채점·데이터·검사기 파일은 고치지 않는다. 바꿔도 되는 것은 실행 옵션(GPU, 스레드, 배치, 경로, 태그)과 내 어댑터 파일뿐이다.
> 보호된 파일을 꼭 고쳐야 하면 먼저 사용자에게 말한다. 그 실행은 "비교 불가"로 기록된다.
> 라이브러리 버전 차이는 경고만 한다. 버전 차이 때문에 "비교 불가"가 되지는 않는다.

Read first: `README.md` (quick start), `사용법.md` (usage), `디코더_작성_가이드.md` (how to write a decoder), `참고서.md` (reference).

Images are not in git. Train 1,600 + val 200 come as one file from Google Drive: `nist_bench_images.tar` (5.54 GB) https://drive.google.com/file/d/1kutC5gl9Z8hwE54NM31Xd7v7-CllCeP1/view?usp=sharing (sha256 `9755ec4a195156a8d01451702d60fe4bc79d6cbef9012ee5224f137cab716469`). Download it, run `tar -xf nist_bench_images.tar` in the clone root, then `python scripts/download_data.py --verify_only`. Hugging Face: TBD.

One-time GitHub setup on the machine that submits: check `gh auth status` or `git config github.user`. If both are missing, tell the user to run `gh auth login` (recommended; it also sets up push auth) or `git config --global github.user <아이디>`, and `git config --global user.name` / `user.email` (for example `<아이디>@users.noreply.github.com`).

## You MAY change

- Run options (see the full list below): GPU / CPU / batch / path / name options.
- `--payload_lengths` (any subset of `0,64,256`). Results are compared only within the same length set.
- `--mode main` or `--mode all`. Both are standard and ranked together: `all` only adds the diag/ext attacks, and the headline numbers (TPR@1%FPR, AUC, BER, tau) come from the same clean+main settings in both modes.
- The user's own adapter / decoder / embedder files and their weights. Put them outside the kit, or in `scripts/adapters/` (for example a copy of `embed_template.py` or `decoder_template.py`). Do NOT put them in `scripts/` itself.
- Paths given through arguments (`--submission_dir`, `--adapter`, `--adapter_kwargs`).
- Installing missing Python packages. Prefer the versions in `requirements.txt`. Other versions are allowed: they only cause a warning.
- The environment variable `NIST_VALIDATOR_PYTHON` (a Python 3.12+ with PyYAML for the official validator).
- `PYTHONPATH` (for example `PYTHONPATH=~/videoseal` for the PixelSeal example).

## Run options (all argparse options)

"OK" = allowed in a comparable run. "DEBUG" = makes the run NOT comparable (see below).

Shared by `run_bench.py`, `embed_submission.py`, `eval_submission.py`:

| Option | Kind | 설명 |
|---|---|---|
| `--adapter FILE.py:Class` | OK (required) | 내 어댑터 클래스 (`파일.py:클래스` 또는 `모듈:클래스`) |
| `--adapter_kwargs JSON` | OK | 어댑터 `__init__`에 넘길 JSON (예: 가중치 경로) |
| `--mode {main,all}` | OK | 공격 세트. `main` 158종(기본), `all` 180종 |
| `--payload_lengths 0,64,256` | OK | 넣을/평가할 메시지 길이 (부분집합) |
| `--device DEVICE` | OK | GPU 분할 없이 돌 때 쓸 장치 (기본 `cuda`) |
| `--dec_batch N` | OK | 디코딩 배치 크기 (기본 32, OOM이면 줄인다) |
| `--gpus LIST\|auto` | OK | 쓸 GPU 번호 (nvidia-smi 번호) 또는 `auto` (빈 GPU 자동 선택) |
| `--max_gpus N` | OK | `--gpus auto`가 고를 최대 GPU 수 (0 = 모두) |
| `--exclude_gpus LIST` | OK | `--gpus auto`가 절대 고르지 않을 GPU |
| `--gpu_max_mem_mib N` | OK | `--gpus auto`의 "빈 GPU" 메모리 기준 (MiB) |
| `--gpu_max_util N` | OK | `--gpus auto`의 "빈 GPU" 사용률 기준 (%) |
| `--cpu_reserve N` | OK | `--workers auto`가 남겨 둘 CPU 스레드 수 |
| `--tag NAME` | OK | 결과 폴더 이름 (`runs/<NAME>`) |
| `--out_dir DIR` | OK | 결과 폴더를 직접 지정 (`--tag`보다 우선) |
| `--bench_root DIR` | DEBUG if not this kit | 키트 루트. 기본값(이 키트)이 아니면 비교 불가 |
| `--val_set nist_bench` | OK (only value) | 평가 이미지 세트. 다른 값은 비교 불가 |
| `--custom_val_dir DIR` | DEBUG | 내 이미지 폴더로 평가 |
| `--limit_imgs N` | DEBUG | 앞쪽 N장만 사용 |

Embedding (`run_bench.py`, `embed_submission.py`):

| Option | Kind | 설명 |
|---|---|---|
| `--embed_threads N` | OK | 프로세스당 PNG 읽기 / WebP 쓰기 스레드 수 (기본 4) |

Evaluation (`run_bench.py`, `eval_submission.py`):

| Option | Kind | 설명 |
|---|---|---|
| `--workers N\|auto` | OK | 프로세스당 CPU 공격 스레드 수 (`auto` = (CPU 스레드 − `--cpu_reserve`) ÷ GPU 수) |
| `--lookahead N` | OK | 디코딩 중인 배치보다 미리 공격해 둘 배치 수 (메모리 ≈ 1+N 배치) |
| `--skip_score` | OK | 채점(`score.py`)을 건너뛴다. 나중에 `python scripts/score.py runs/<이름>`으로 채점 |
| `--submission_dir DIR` | OK | 이미 만든 NIST 제출 폴더를 평가 (읽기만 한다, 임베딩 안 함) |
| `--limit_settings N` | DEBUG | 앞쪽 N개 공격 설정만 사용 |
| `--skip_fidelity` | DEBUG | 화질(PSNR·SSIM·LPIPS) 측정을 건너뛴다 |
| `--skip_validator` | DEBUG | 평가 단계의 NIST 공식 검사기를 건너뛴다 |

`run_bench.py` only:

| Option | Kind | 설명 |
|---|---|---|
| `--reuse_embedded` | OK | 이미 임베딩한 `runs/<tag>` 폴더를 다시 평가한다 (1단계 건너뛰기) |
| `--skip_fingerprint` | OK | `scripts/attack_fingerprint.py` 검사를 끈다. 이 키트에는 그 파일이 없어서 원래 건너뛴다 |

`eval_submission.py` only:

| Option | Kind | 설명 |
|---|---|---|
| `--run_dir DIR` | OK | `embed_submission.py`가 만든 실행 폴더를 평가 (`--submission_dir`과 둘 중 하나) |

Internal options (the kit passes them to its own GPU sub-processes; never set them by hand):
`--shard`, `--embed_shard`, `--staging_run_dir`.

`submit_result.py` (write one scored run as a team submission file and push it; protected file, do not edit it):

| Option | Kind | 설명 |
|---|---|---|
| `--run_dir DIR` | required | 채점이 끝난 결과 폴더 (`summary.json`이 있어야 한다) |
| `--github LOGIN` | OK | 사용자의 GitHub 아이디 (`submissions/<LOGIN>/` 폴더). 없으면 환경 변수 `NIST_BENCH_GITHUB`, `gh api user`, `git config github.user` 순서로 찾는다 |
| `--method TEXT` | OK | 웹 리더보드의 "방법" (120자 이내). 기본: 제출 시각 `YYYYMMDD-HHMMSS` (예: `20261217-104512`) |
| `--note TEXT` | OK | 짧은 공개 메모 (200자 이내, 경로 금지). 웹 툴팁에 보인다 |
| `--baseline` | OK (kit maintainers) | 기준선 실행으로 표시 (`"baseline": true`, 「기준선」 배지, 시상대에서 빠진다) |
| `--run_id NAME` | OK | 파일 이름 (기본: 결과 폴더 이름) |
| `--replace` | OK | 같은 run_id 의 내 제출 파일을 바꾼다 |
| `--no_push` | OK | 올리지 않는다: 파일만 쓰고 git 명령을 보여 준다 (기본은 `git add` / `commit` / `pull --rebase` / `push`). `--push` 는 예전 옵션, 아무 일도 안 한다 |
| `--repo DIR` | OK | 파일을 쓸 다른 clone (기본: 이 키트가 든 저장소) |
| `--dry_run` | OK | 파일 내용만 보여 준다. 아무것도 쓰지 않는다 |
| `--hide RUN_ID` | OK | 내 제출 하나를 숨긴다 (`"visibility": "hidden"`, 파일은 남는다). 커밋 1개 + push (`--no_push` 면 커밋만) |
| `--unhide RUN_ID` | OK | 숨긴 내 제출을 다시 보이게 한다. 커밋 1개 |
| `--delete RUN_ID` | OK | 내 제출 파일을 지운다 (git 기록에는 남는다). 커밋 1개 |

- The script finds the GitHub login and prints its source (`GitHub 아이디: ... (찾은 곳: ...)`). Show it to the user and confirm it is theirs. Never guess a login, and never submit for someone else.
- Run `--dry_run` first and show the user the summary. Write and push only when the user agrees (a run without `--dry_run` / `--no_push` pushes).
- If the script stops with the setup guide (no login, or no `user.name` / `user.email`), show the guide to the user. Do not set git config for them unless they ask.
- Change files only in `submissions/<the user's login>/`. GitHub Actions rejects a push that changes another person's folder.
- Never edit a submission file by hand (only exception: the one line `"visibility": "hidden"`; prefer `--hide`). Never put secrets, paths or private notes in `--method`: the repo is public.
- Hide, unhide or delete only the user's own runs, and only when the user asks (`--hide` / `--unhide` / `--delete RUN_ID`, `--dry_run` first).
- Never edit `data/` (`leaderboard.json`, `results.csv`): GitHub Actions makes and commits it. A push that changes it is rejected.
- Submitting a NOT comparable run is allowed. It appears only in the "전체 기록" list of the web leaderboard, never in the ranking.
- If the machine cannot push (no GitHub auth), write the file with `--no_push` and tell the user to copy that one file to the same path in a clone that can push. If a push failed on auth, the local commit stays; point the user to `gh auth login` (or SSH key setup).

## You MUST NOT change (protected)

- `nist_attacks.py` (the 180 attacks) and `ATTACK_SPEC.md`.
- `scripts/score.py` (scoring).
- Every other file directly in `scripts/` (`run_bench.py`, `embed_submission.py`, `eval_submission.py`, `resources.py`, `leaderboard.py`, `export_payloads.py`, `self_check.py`, `kit_integrity.py`, `make_kit_manifest.py`, `submissions.py`, `download_data.py`, `submit_result.py`).
- `scripts/adapters/base.py` and `scripts/adapters/__init__.py` (the adapter contract).
- `inputs/instructions.xml` and `inputs/payloads_*.csv` (the messages to embed).
- `val/` images, `val/metadata.csv`, `manifests/val_manifest.csv`, `manifests/val_topics.csv`.
- `configs/` (the official NIST validator, and `data_source.json` = the Hugging Face image repo) and `weights/` (R-LPIPS weights).
- `.github/workflows/`, `site/`, `data/`, `.gitattributes`, `.gitignore` (the repo machinery). Other people's folders in `submissions/`.
- `kit_manifest.json`. Never regenerate it (`scripts/make_kit_manifest.py` is for the kit maintainers only).

## Protected run options (debug only)

These make a result NOT comparable. Use them only for quick checks, and say so to the user:

- `--limit_imgs`, `--limit_settings`.
- `--skip_fidelity`, `--skip_validator`.
- `--custom_val_dir`, a different `--val_set` or `--bench_root`.
- Any change of a seed or spec constant (`SPEC_SEED`, `SPEC_VERSION`, `PAYLOAD_SEED`).

An incomplete submission is NOT comparable too (kit 1.2): for each evaluated payload length, the submission folder
must hold all 200 val images. Fewer images, evaluated without `--limit_imgs`, record
`"incomplete submission: N of 200 images"` and `"comparable": false`.

## If the kit does not run in the user's environment

1. Fix it with arguments first (GPU choice, `--workers`, `--dec_batch`, `--device cpu`, `NIST_VALIDATOR_PYTHON`).
2. Then fix it in the user's own adapter file (resize, dtype, device, imports).
3. Then install or change packages. A version different from `requirements.txt` is fine: it is a warning only.
4. Only if nothing else works, change a protected file. Before you do, tell the user which file and why. The run will print a WARNING and record `"comparable": false`.

## Integrity check (warn only)

- Every embed and eval run compares the kit with `kit_manifest.json`: SHA-256 of the protected files, the protected run options, the spec constants and the library versions. It takes under a second (about 0.2-0.7 s).
- On any difference it prints a `WARNING [kit check ...]` block that lists what differs. The run always continues.
- `"comparable": false` comes ONLY from modified/added protected files, protected run options, changed spec constants or an incomplete submission (fewer than 200 images).
- Library version differences are warnings only. `"comparable"` stays true. OpenCV and Pillow differences get a stronger warning (they run the JPEG/WebP/resize attacks, so scores can shift a little). A torch warning is expected on RTX 50 series GPUs (sm_120): they need a cu128 torch build.
- The result goes to `meta.json` and `summary.json`: `"kit_integrity": {...}`, `"comparable": true/false` and `"warnings": [...]` (every warning text). `leaderboard.py` marks not comparable runs with `⚠ NOT COMPARABLE`.
- Do not hide, silence or work around this check. If it warns, report the warning to the user.

## Adapter contract (short)

- Input image: numpy `uint8`, shape `(H, W, 3)`, RGB. Any size from about 160 px to about 8000 px.
- `decode_image(img, payload_length)` returns `DecodeOutput(extracted_payload, detection_score, payload_score)`.
- `detection_score` in [0, 1], higher = watermarked. Zero-bit: `extracted_payload=""`, `payload_score=None`. 64/256-bit: a `'0'/'1'` string of exactly that length and a score in [0, 1].
- Decoding is deterministic. The decoder never sees the ground-truth payload.
- Full rules: the top of `scripts/adapters/base.py`.
