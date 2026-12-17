# NIST 워터마크 챌린지 — 팀 내부 벤치 키트와 리더보드

NIST GenAI 2026 이미지 워터마크 챌린지(Phase 1, Post-Hoc)를 준비하는 우리 팀의 **공용 평가 키트**와 **결과 리더보드**다.
모두가 같은 이미지 200장, 같은 공격 180종, 같은 채점으로 평가한다. 그래서 서로의 점수를 바로 비교할 수 있다.

- **웹 리더보드**: https://bo-oseng.github.io/nist_watermark_challenge_internal_leaderboard/
- **팀원 매뉴얼 (설치 → 이미지 받기 → 평가 → 제출)**: [`manual.md`](manual.md)
- 키트 버전 1.2 (공격 명세 `NIST_eval_v1`, 채점 `score_v2`). 쉬운 안내: [`사용법.md`](사용법.md). 세부 규칙: [`참고서.md`](참고서.md).
  디코더 쓰는 법: [`디코더_작성_가이드.md`](디코더_작성_가이드.md). AI 코딩 도구 규칙: [`AGENTS.md`](AGENTS.md).
- 공개 저장소다. 제출 파일(점수, run_id, 방법 이름, GitHub 아이디)은 누구나 볼 수 있다.
- **결과 표**: [`data/results.csv`](data/results.csv) (GitHub 에서 열면 표로 보인다), [`data/leaderboard.json`](data/leaderboard.json).
  `results.csv` 하나에 모든 열이 있다: 공식 지표 열 다음에 추가 열 (완전 복원 64·256, 길이별 TPR·FPR·AUC·Brier, 최악 설정, 이미지 종류별 화질).
  GitHub Actions 봇이 push 마다 다시 만들어 커밋한다.
- **이미지** (git 에 없다): Google Drive 의
  [`nist_bench_images.tar` (5.54 GB, train 1,600장 + val 200장)](https://drive.google.com/file/d/1kutC5gl9Z8hwE54NM31Xd7v7-CllCeP1/view?usp=sharing).
  sha256 `9755ec4a195156a8d01451702d60fe4bc79d6cbef9012ee5224f137cab716469`.
  받아서 clone 폴더 맨 위에서 `tar -xf nist_bench_images.tar` 로 풀고 `python scripts/download_data.py --verify_only` 로 확인한다.
  Hugging Face: [ses7720/nist_watermark_internal_bench_data](https://huggingface.co/datasets/ses7720/nist_watermark_internal_bench_data) (`python scripts/download_data.py` 또는 [`manual.md`](manual.md) 3-B).

## 빠른 시작

```bash
# 0. 처음 한 번: GitHub 설정 확인 (제출할 컴퓨터에서)
gh auth status                    # 또는: git config github.user
# 없으면 한 번만 설정한다:
#   gh auth login                                   (권장. git push 인증도 된다)
#   또는 git config --global github.user <아이디>
#   git config --global user.name "<이름>"
#   git config --global user.email "<이메일>"       (예: <아이디>@users.noreply.github.com)

# 1. 받기 (Linux, Python 3.10+, GPU)
git clone https://github.com/bo-oseng/nist_watermark_challenge_internal_leaderboard.git
cd nist_watermark_challenge_internal_leaderboard
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. 이미지 (train 1,600장 + val 200장): 위 Google Drive 의 nist_bench_images.tar 를 이 폴더에 받는다
tar -xf nist_bench_images.tar
python scripts/download_data.py --verify_only     # 받은 파일마다 MD5 확인
python scripts/self_check.py                      # FAIL 줄이 없으면 된다

# 3. 임베딩 + 공격 + 채점 (내 어댑터 파일 하나. 템플릿: scripts/adapters/)
python scripts/run_bench.py --tag my_model_256 \
  --adapter scripts/adapters/my_adapter.py:MyEmbedder --adapter_kwargs '{"ckpt": "/path/to/ckpt.pth"}' \
  --payload_lengths 256 --mode all --gpus auto --workers auto
# 결과: runs/my_model_256/report.md, summary.json

# 4. 제출 파일 만들고 올리기 (GitHub 아이디는 gh 로그인 또는 git config github.user 에서 찾는다)
python scripts/submit_result.py --run_dir runs/my_model_256             # 파일 쓰기 + 로컬 미리 보기 (_local/)
python -m http.server 8000 --directory _local                           # http://localhost:8000 에서 확인
python scripts/submit_result.py --run_dir runs/my_model_256 --push      # 올리기: commit + push
```

모델 없이 먼저 파이프라인만 확인하려면 `사용법.md` 2.5절의 dummy 실행을 한다.

## 제출하는 법

한 번 제출 = 파일 하나: `submissions/<내 GitHub 아이디>/<run_id>.json`. git 기록이 곧 제출 기록이다.
순서: 실행 → `submit_result.py` (로컬 미리 보기) → `submit_result.py --push` → GitHub Actions 가 파일을 검사하고 웹 리더보드를 몇 분 안에 다시 만든다.
제출은 git push 로만 한다 (웹 화면에서 올리는 기능은 없다).

- **기본은 로컬 미리 보기**다: `python scripts/submit_result.py --run_dir runs/<이름>` 은 파일을 쓰고 `_local/` 에
  웹 리더보드 사본을 만든다. git 은 건드리지 않는다.
- **평가한 컴퓨터에서 push 가 될 때**: 같은 명령에 `--push` 를 붙이면 add, commit, pull --rebase, push 까지 한다. GitHub 아이디는 `--github`, 환경 변수 `NIST_BENCH_GITHUB`, `gh` 로그인,
  `git config github.user` 순서로 찾는다. 설정이 없으면 아무것도 바꾸지 않고 설정 명령을 보여 준다.
  push 가 인증에서 막히면 커밋은 남고 `gh auth login` (또는 SSH 키) 안내가 나온다.
- **평가 서버에 GitHub 로그인이 없을 때**: `--push` 없이 실행해서 파일만 만든다. 그 파일 하나를 push 되는 컴퓨터의 clone 에
  **같은 경로**로 복사한 뒤 거기서 올린다.

  ```bash
  scp 서버:~/nist_watermark_challenge_internal_leaderboard/submissions/<아이디>/<run_id>.json submissions/<아이디>/
  python scripts/submissions.py validate            # (선택) 올리기 전 검사
  git add submissions/<아이디>/<run_id>.json && git commit -m "submit: <아이디>/<run_id>"
  git pull --rebase && git push
  ```

- 내 폴더(`submissions/<내 아이디>/`)만 바꾼다. 다른 사람 폴더를 바꾼 push 는 검사에서 실패한다 (저장소 주인은 예외).
- **방법 이름**(웹 리더보드의 "방법" 칸): `--method "내 모델 v2"`. 안 주면 **제출 시각**(이 컴퓨터의 시각, `YYYYMMDD-HHMMSS`,
  예: `20261217-104512`)이 이름이 된다. 같은 run_id 를 `--method` 없이 다시 내면 파일에 있던 이름을 그대로 쓴다.
- 같은 run_id 를 다시 내려면 `--replace` (바꾸기) 또는 `--run_id <새 이름>` (따로 남기기).
- **기준선**: `--baseline` 을 주면 `"baseline": true` 가 들어간다 (예: 튜닝하지 않은 공개 모델). 순위에는 그대로 들어가고 「기준선」 배지가
  붙는다. 시상대(1~3위 카드)에서는 빠진다. 지금 기준선: `submissions/bo-oseng/pixelseal_main.json`
  (PixelSeal 원본, Meta release, 튜닝 없음, 0/64/256 비트, mode main). 같은 0/64/256 조합에 우리 모델
  `icip_dualbranch_main.json` (DualBranchSeal 원본, ICIP 2026 제출, 기준선 아님)이 있다. 웹은 처음에 0/64/256 조합을 연다.
- **숨기기 / 다시 보이기 / 지우기** (내 제출만): 파일에 `"visibility": "hidden"` 이 있으면 리더보드, 「전체 기록」, `results.csv` 에서
  빠진다. 파일은 저장소에 남는다. 명령 한 줄이 커밋 하나를 만들고 올린다 (`--no_push` 면 커밋만):

  ```bash
  python scripts/submit_result.py --hide <run_id>     # 숨기기
  python scripts/submit_result.py --unhide <run_id>   # 다시 보이기
  python scripts/submit_result.py --delete <run_id>   # 파일 지우기 (git 기록에는 남는다)
  ```

- 제출 파일은 손으로 고치지 않는다 (예외: `"visibility"` 한 줄). 비밀, 경로, 개인 메모를 `--method` 에 쓰지 않는다 (공개 저장소).
- `data/` 는 봇이 만든다. 손으로 고친 push 는 검사에서 실패한다.
- 자세한 설명과 오류 대처: `사용법.md` 7.4절.

## 비교 규칙

점수는 **같은 조건끼리만** 비교한다. 리더보드도 그렇게 나눈다.

- **비트 조합**(`--payload_lengths`: 0/64/256, 256 등)이 같아야 한다. 웹 리더보드는 비트 조합마다 따로 보여 준다.
- **모드**는 `main`(공격 158종) 또는 `all`(180종)만 순위에 들어간다. 두 모드는 **같은 순위에서 비교한다**: `all` 은 `main` 에
  진단용(diag)·확장(ext) 공격만 더한 것이고, 순위 숫자(TPR@1%FPR, AUC, BER, τ)는 두 모드 모두 같은 clean+main 설정 157종에서
  나온다 (`scripts/score.py`). 종합 점수는 A~H 공격 그룹을 같은 무게로 평균한다. 웹에서는 줄에 마우스를 올리거나 「전체 기록」에서 모드를 본다.
- val 200장을 **모두** 넣어야 한다. 적으면 "불완전 제출"이라 비교 불가다.
- **보호된 파일을 고치지 않는다**: 공격(`nist_attacks.py`), 채점(`scripts/score.py` 등 `scripts/` 바로 아래 `.py` 전부), 메시지(`inputs/`),
  val 이미지와 목록, `configs/`, `weights/`, `kit_manifest.json`. 실행할 때마다 키트가 `kit_manifest.json` 과 비교하고, 다르면 결과에
  `"comparable": false` 를 남긴다.
- 디버그 옵션(`--limit_imgs`, `--limit_settings`, `--skip_fidelity`, `--skip_validator`, `--custom_val_dir`)을 쓴 결과는 비교 불가다.
- 라이브러리 버전 차이는 **경고만** 한다 (비교 가능으로 남는다). OpenCV·Pillow 차이는 더 강한 경고가 나온다.
- 학습은 `train/` 만 쓴다. `val/` 로 학습하거나 튜닝하지 않는다.
- 비교 불가 결과도 제출해도 된다. 웹 리더보드의 「전체 기록」에만 보이고 순위에는 들어가지 않는다.

웹 리더보드의 기본 순서: TPR@1%FPR 높은 순 → AUC 높은 순 → 평균 BER 낮은 순. 종합 점수는 따로 없다.
정렬 기준(TPR@1%FPR, FPR, AUC, Brier, BER, PSNR, SSIM, LPIPS, R-LPIPS, 공격 그룹별 TPR)과 제출자는 화면에서 고른다.
화면 위쪽 탭 네 개:

| 탭 | 내용 |
|---|---|
| **리더보드** (`#leaderboard`) | 시상대, 표, 「전체 기록」. NIST 공식 지표만 |
| **공격 그룹별** (`#attacks`) | A~H 그룹별 TPR 표, 그룹 TPR 로 정렬 |
| **추가분석** (`#analysis`) | 길이(0/64/256)별 TPR·FPR·AUC·Brier, 최악 설정(TPR 가장 낮은 main 설정)과 TPR<90% 설정 수, Camera_Capture/Synthetic 별 PSNR·SSIM·LPIPS·R-LPIPS. 순위 없음, 열 이름으로 정렬 |
| **추가지표** (`#metrics`) | 완전 복원 64·256. 순위 없음, 열 이름으로 정렬 |

네 탭 모두 비트 조합·제출자 필터가 같다. 주소 끝의 `#attacks`, `#analysis`, `#metrics` 로 그 탭을 바로 연다.

## 저장소 구성

| 위치 | 내용 |
|---|---|
| `scripts/`, `nist_attacks.py`, `ATTACK_SPEC.md`, `inputs/`, `manifests/`, `configs/`, `weights/` | 평가 키트 (1.2) |
| `train/`, `val/` | 이미지 설명(`METADATA.md`, `metadata.csv`)만 git 에 있다. 이미지는 Google Drive 의 `nist_bench_images.tar` 를 풀어 넣는다 |
| `submissions/<GitHub 아이디>/<run_id>.json` | 팀 제출 파일 |
| `site/index.html` | 웹 리더보드 화면 |
| `data/leaderboard.json`, `data/results.csv` | 리더보드 데이터 (숨긴 제출 제외). 봇(github-actions)이 바뀔 때만 커밋한다 (`[skip ci]`). 사람은 고치지 않는다 |
| `.github/workflows/pages.yml` | push 마다 제출 검사 (`scripts/submissions.py`) + `data/` 커밋 + GitHub Pages 배포 |
| `runs/` | 내 실행 결과 (git 에 올라가지 않는다) |

## 저장소 주인(관리자)이 할 일

1. **GitHub Pages 켜기**: Settings → Pages → Build and deployment → Source: **GitHub Actions**. 그다음 Actions 탭에서
   `leaderboard` 워크플로를 한 번 실행한다 (Run workflow). 첫 push 의 배포는 Pages 를 켜기 전이라 실패할 수 있다.
2. **팀원 초대**: Settings → Collaborators → Add people (팀원의 GitHub 아이디). 초대받은 사람만 push 할 수 있다.
3. **이미지 배포**: Google Drive 의 `nist_bench_images.tar` (train 1,600장 + val 200장, 위 링크). Hugging Face: `ses7720/nist_watermark_internal_bench_data`
   (`configs/data_source.json`, `scripts/prepare_hf_upload.md`). 이미지를 바꾸면 tar 를 다시 올리고, 보호된 파일이 바뀌면 manifest 를 다시 만든다.
4. 보호된 파일을 고칠 때마다 `make_kit_manifest.py` 를 다시 실행한다 (val 이미지가 있는 clone 에서). 안 하면 Actions 의 `check-kit` 이 실패한다.
5. 잘못 올라온 제출은 주인이 고치거나 지운다 (주인은 모든 폴더를 바꿀 수 있다).
6. `data/` 커밋은 Actions 의 `GITHUB_TOKEN` 으로 한다 (워크플로의 `contents: write`). main 에 branch protection 을 켜면 봇 push 가
   막힐 수 있다 (그때는 경고만 나오고 웹 배포는 된다). Settings → Actions → General → Workflow permissions 가 읽기 전용이어도
   워크플로 안의 `permissions:` 가 우선한다.
