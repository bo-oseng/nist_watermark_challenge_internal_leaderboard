# (관리자) 키트 이미지를 Hugging Face 에 올리는 법

팀원은 이 문서를 볼 필요가 없다. 팀원은 Google Drive 의 tar 로 이미지를 받는다:
[`nist_bench_images.tar`](https://drive.google.com/file/d/1kutC5gl9Z8hwE54NM31Xd7v7-CllCeP1/view?usp=sharing)
(5.54 GB, train 1,600장 + val 200장), sha256 `9755ec4a195156a8d01451702d60fe4bc79d6cbef9012ee5224f137cab716469`.

## 지금 상태

- 팀원용 이미지 배포: Google Drive 의 `nist_bench_images.tar`. Hugging Face: TBD.
- 키트의 `configs/data_source.json` 의 `repo_id` 가 Hugging Face 데이터셋 저장소를 가리킨다 (`revision` = `main`).
- `scripts/download_data.py` 가 이미지마다 `manifests/val_manifest.csv`, `manifests/train_manifest.csv` 의 MD5 와 비교한다.

```bash
tar -xf nist_bench_images.tar                  # clone 맨 위 폴더에서. train 1,600장 + val 200장
python scripts/download_data.py --verify_only  # MD5 확인: val 200/200, train 1600/1600
```

이미지(train 1,600장 약 4.6 GB, val 200장 약 580 MB)는 git 에 넣지 않는다. 데이터셋 저장소는 키트와 같은 구조다:

```text
ses7720/nist_watermark_internal_bench_data   (repo type: dataset)
├── README.md                                (데이터셋 카드: 출처와 라이선스)
├── val/Camera_Capture/001.png ... 100.png
├── val/Synthetic/101.png ... 200.png
├── train/Camera_Capture/div2k_0001.png ...
└── train/Synthetic/dalle3_*.png ...
```

**출처와 라이선스**: DIV2K(연구용 라이선스)와 DALL·E 3 공개 데이터셋(`OpenDatasets/dalle-3-dataset`). 데이터셋 카드에 적었다.
저장소 자체는 라이선스를 더하지 않는다. 각 이미지는 원래 출처의 조건을 따른다.

## 다시 올리거나 새로 만들 때

```bash
pip install -U huggingface_hub          # hf 명령이 들어 있다
hf auth login                           # 쓰기(write) 권한 토큰. 토큰은 파일이나 git 에 남기지 않는다
cd <이미지가 든 키트 원본 폴더>          # train/, val/ 이 바로 아래에 있는 폴더

# val (작다): 폴더 하나를 저장소의 val/ 로
hf upload ses7720/nist_watermark_internal_bench_data val val --repo-type dataset --commit-message "val images (200)"

# train (4.6 GB, 파일 1,600개): 큰 폴더용 명령. 중간에 끊겨도 다시 실행하면 이어서 올린다
hf upload-large-folder ses7720/nist_watermark_internal_bench_data . --repo-type dataset --include "train/**"
```

- `hf upload <repo> <로컬 폴더> <저장소 안 경로>` 는 한 번의 커밋으로 올린다. train 처럼 크면 `hf upload-large-folder` 가 안전하다
  (현재 폴더 구조 그대로 올리고, `--include "train/**"` 로 train 만 고른다). 진행 기록을 `./.cache/huggingface/` 에 남긴다.
  다 올린 뒤 지워도 된다.
- 올린 뒤 파일 수를 확인한다: val 200 PNG, train 1,600 PNG.
  `https://huggingface.co/api/datasets/ses7720/nist_watermark_internal_bench_data` 의 `siblings` 목록으로도 셀 수 있다.
- 올린 파일은 키트 원본과 **바이트 단위로 같아야** 한다 (다시 인코딩하거나 크기를 바꾸지 않는다). 하나라도 MD5 가 다르면
  `download_data.py` 가 종료 코드 1 로 끝난다.

## 저장소를 바꿀 때 (다른 이름이나 다른 계정)

1. `configs/data_source.json` 의 `"repo_id"` 를 `<owner>/<name>` 으로 바꾼다.
2. `configs/` 는 보호된 폴더라서 무결성 기준을 다시 만든다. val 이미지가 있는 clone 에서:

   ```bash
   python scripts/make_kit_manifest.py
   git add configs/data_source.json kit_manifest.json
   git commit -m "data: Hugging Face 이미지 저장소 바꾸기" && git push
   ```

3. 새 clone 에서 확인한다:

   ```bash
   python scripts/download_data.py --val_only     # 200/200 MD5 일치
   python scripts/self_check.py
   ```

비공개 저장소로 바꾸면 팀원은 `hf auth login` 을 한 번 하거나 환경 변수 `HF_TOKEN` 을 준다 (`download_data.py` 가 그대로 쓴다).
