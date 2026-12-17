# 팀원 매뉴얼

## 링크

| 항목 | 주소 |
|---|---|
| 리더보드 | https://bo-oseng.github.io/nist_watermark_challenge_internal_leaderboard/ |
| 코드 | https://github.com/bo-oseng/nist_watermark_challenge_internal_leaderboard |
| 이미지 (Google Drive) | https://drive.google.com/file/d/1kutC5gl9Z8hwE54NM31Xd7v7-CllCeP1/view?usp=sharing |
| 이미지 (Hugging Face) | https://huggingface.co/datasets/ses7720/nist_watermark_internal_bench_data |

이미지 묶음: `nist_bench_images.tar` (5.54 GB, train 1,600장 + val 200장)
sha256 `9755ec4a195156a8d01451702d60fe4bc79d6cbef9012ee5224f137cab716469`

## 1. 처음 한 번: GitHub 설정

저장소 주인에게 GitHub 아이디를 알려 협업자 초대를 받는다. 제출할 컴퓨터에서:

```bash
gh auth status                    # 또는: git config github.user
# 없으면:
gh auth login                     # 권장. push 인증까지 된다
# 또는
git config --global github.user <아이디>
git config --global user.name "<이름>"
git config --global user.email "<아이디>@users.noreply.github.com"
```

## 2. 코드 받기

```bash
git clone https://github.com/bo-oseng/nist_watermark_challenge_internal_leaderboard.git
cd nist_watermark_challenge_internal_leaderboard
# 권장 버전 (기준 서버와 같은 버전). 다른 버전도 되고, 평가 때 경고만 뜬다.
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

- RTX 50 시리즈(5070 Ti, 5090 등)는 cu128 빌드가 필요하다: `--index-url https://download.pytorch.org/whl/cu128`.
- 이미 torch 가 깔린 환경을 그대로 쓰려면 torch 줄을 빼고 설치한다:
  `grep -v '^torch' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt`

## 3. 이미지 받기 (clone 폴더에서)

### A. Google Drive (gdown)

```bash
pip install gdown
gdown 1kutC5gl9Z8hwE54NM31Xd7v7-CllCeP1          # nist_bench_images.tar
sha256sum nist_bench_images.tar                 # 위 sha256 과 같아야 한다
tar -xf nist_bench_images.tar                   # train/, val/ 이 생긴다
```

### B. Hugging Face

```bash
./nist.sh data            # Hugging Face 에서 받고 MD5 확인 + 환경 확인
```

### 확인 (A 로 받았을 때)

```bash
./nist.sh check           # FAIL 줄이 없으면 된다
```

## 4. 평가

`nist.sh` 하나로 평가부터 올리기까지 한다. 다른 파이썬을 쓰려면 앞에 `PYTHON=/path/to/python` 을 붙인다.

### 4-1. 어댑터 만들기

어댑터 = 내 모델을 벤치에 연결하는 파이썬 파일 하나. 워터마크를 넣는 함수와 읽는 함수를 채운다.
템플릿: `scripts/adapters/`, 작성법: `디코더_작성_가이드.md`.

### 4-2. 평가 돌리기

```bash
./nist.sh quick <어댑터파일.py>:<클래스이름> <체크포인트경로>              # 빠른 확인 (3장, 공격 10개. 비교 대상 아님)
./nist.sh eval <결과폴더명> <어댑터파일.py>:<클래스이름> <체크포인트경로>   # 본 평가 (200장 x 공격 180종 x 0/64/256비트)
```

- 결과: `runs/<결과폴더명>/` (`report.md`, `summary.json`).
- `<어댑터파일.py>:<클래스이름>` 은 "어떤 파일 안의 어떤 클래스"를 뜻한다. 예: `~/my_adapter.py:MyAdapter`.
- `<결과폴더명>` 은 `eval` 에 적은 이름이다. `preview`, `upload`, `hide` 등에도 같은 이름을 쓴다.
- 체크포인트 대신 어댑터 인자를 JSON 으로 줄 수도 있다: `'{"ckpt": "...", "device": "cuda"}'`.

## 5. 제출 1단계: 로컬 미리 보기 (나만 보기)

```bash
./nist.sh preview <결과폴더명> "내 방법 이름"
```

제출 파일(`submissions/<내 아이디>/<결과폴더명>.json`)을 만들고 http://localhost:8000 에 띄운다 (끝내기: Ctrl+C).
팀원 결과 사이에서 내 순위가 실제 사이트와 같은 화면으로 보인다. 올리지 않았으니 다른 사람에게는 안 보인다.

- 다시 실행하면 새 내용으로 바뀐다 (방법 이름을 바꿔도 된다).
- 방법 이름을 빼면 제출 시각(`YYYYMMDD-HHMMSS`)이 이름이 된다.
- 안 올리기: `submissions/<내 아이디>/` 에 생긴 json 파일을 지운다.

## 6. 제출 2단계: 올리기

```bash
./nist.sh upload <결과폴더명>
```

- 1단계에서 만든 파일을 commit + push 한다. 1~2분 뒤 리더보드에 반영된다.

### 숨기기 / 다시 보이기 / 삭제

```bash
./nist.sh hide <결과폴더명>      # 리더보드에서 숨김 (파일은 남음)
./nist.sh unhide <결과폴더명>    # 다시 보이기
./nist.sh delete <결과폴더명>    # 파일 삭제 (git 기록에는 남음)
```

셋 다 commit + push 까지 한다. 자기 제출만 바꿀 수 있다.

## 7. 규칙

- `nist_attacks.py`, `scripts/`, `configs/` 등 보호된 파일을 고치면 결과가 "비교 불가"가 된다.
- 순위는 비트 조합(0/64/256, 256 등)이 같은 결과끼리만 비교한다.
- 기준선: PixelSeal 원본, DualBranchSeal 원본 (ICIP 2026 제출).
- 세부 옵션은 `python scripts/<이름>.py --help` (`run_bench`, `preview_result`, `upload_result`).
