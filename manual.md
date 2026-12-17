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
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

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
pip install -U huggingface_hub
hf download ses7720/nist_watermark_internal_bench_data --repo-type dataset \
  --include "train/**" "val/**" --local-dir .
```

val 200장만 필요하면 `--include "val/**"`.

### 확인

```bash
python scripts/download_data.py --verify_only   # 파일마다 MD5 확인
python scripts/self_check.py                    # FAIL 줄이 없으면 된다
```

## 4. 평가

어댑터 작성: `디코더_작성_가이드.md`, 템플릿 `scripts/adapters/`.

```bash
# 빠른 확인 (3장, 공격 10개, 비교 불가로 표시됨)
python scripts/run_bench.py --tag my_try \
  --adapter ~/my_adapter.py:MyAdapter --adapter_kwargs '{"ckpt": "/path/to/ckpt.pth"}' \
  --payload_lengths 256 --limit_imgs 3 --limit_settings 10 \
  --gpus auto --max_gpus 1 --workers auto

# 본 평가 (200장 x 0/64/256)
python scripts/run_bench.py --tag my_model_v1 --mode main \
  --adapter ~/my_adapter.py:MyAdapter --adapter_kwargs '{"ckpt": "/path/to/ckpt.pth"}' \
  --gpus auto --workers auto
```

결과: `runs/<tag>/report.md`, `runs/<tag>/summary.json`.

## 5. 제출

```bash
python scripts/submit_result.py --run_dir runs/my_model_v1 --dry_run   # 내용 확인
python scripts/submit_result.py --run_dir runs/my_model_v1 --method "내 방법 이름"
```

- commit + push 까지 한다. 1~2분 뒤 리더보드에 반영된다.
- `--method` 를 빼면 제출 시각(`YYYYMMDD-HHMMSS`)이 이름이 된다.
- 숨기기 / 다시 보이기 / 삭제: `--hide <run_id>`, `--unhide <run_id>`, `--delete <run_id>`.

## 6. 규칙

- `nist_attacks.py`, `scripts/`, `configs/` 등 보호된 파일을 고치면 결과가 "비교 불가"가 된다.
- 순위는 비트 조합(0/64/256, 256 등)이 같은 결과끼리만 비교한다.
- 기준선: PixelSeal 원본, DualBranchSeal 원본 (ICIP 2026 제출).
