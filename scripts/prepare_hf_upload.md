# (관리자) 키트 이미지를 Hugging Face 에 올리는 법

팀원은 이 문서를 볼 필요가 없다. 팀원은 `python scripts/download_data.py --val_only` 만 실행한다.

이미지(train 1,600장 약 4.6 GB, val 200장 약 580 MB)는 git 에 넣지 않는다. Hugging Face 데이터셋 저장소 하나에
키트와 같은 구조로 올린다:

```text
<owner>/<name>   (repo type: dataset)
├── val/Camera_Capture/001.png ... 100.png
├── val/Synthetic/101.png ... 200.png
├── val/metadata.csv, val/METADATA.md        (있어도 된다. download_data.py 는 PNG 만 받는다)
├── train/Camera_Capture/div2k_0001.png ...
└── train/Synthetic/dalle3_*.png ...
```

## 1. 저장소 만들기 (웹)

1. https://huggingface.co/new-dataset 에서 데이터셋 저장소를 만든다.
2. **공개 범위**: 이미지 출처는 DIV2K(연구용 라이선스)와 DALL·E 3 공개 데이터셋(`OpenDatasets/dalle-3-dataset`)이다.
   다시 배포해도 되는지 확실하지 않으면 **Private** 으로 만들고, 팀원을 Hugging Face 조직(organization)에 넣거나
   읽기 전용 토큰을 나눠 준다. 팀원은 `hf auth login` 또는 환경 변수 `HF_TOKEN` 으로 받는다.

## 2. 올리기 (이미지 원본이 있는 서버에서)

```bash
pip install -U huggingface_hub          # hf 명령이 들어 있다
hf auth login                           # 쓰기(write) 권한 토큰
cd <이미지가 든 키트 원본 폴더>          # train/, val/ 이 바로 아래에 있는 폴더

# val (작다): 폴더 하나를 저장소의 val/ 로
hf upload <owner>/<name> val val --repo-type dataset --commit-message "val images (200)"

# train (4.6 GB, 파일 1,600개): 큰 폴더용 명령. 중간에 끊겨도 다시 실행하면 이어서 올린다
hf upload-large-folder <owner>/<name> . --repo-type dataset --include "train/**"
```

- `hf upload <repo> <로컬 폴더> <저장소 안 경로>` 는 한 번의 커밋으로 올린다. train 처럼 크면 `hf upload-large-folder` 가 안전하다
  (현재 폴더 구조 그대로 올리고, `--include "train/**"` 로 train 만 고른다). 진행 기록을 `./.cache/huggingface/` 에 남긴다.
  다 올린 뒤 지워도 된다.
- 올린 뒤 웹에서 파일 수를 확인한다: val 200 PNG, train 1,600 PNG.

## 3. 키트에 연결

1. `configs/data_source.json` 의 `"repo_id"` 를 `<owner>/<name>` 으로 바꾼다 (`revision` 은 보통 `main`).
2. `configs/` 는 보호된 폴더라서 무결성 기준을 다시 만든다. val 이미지가 있는 clone 에서:

   ```bash
   python scripts/make_kit_manifest.py
   git add configs/data_source.json kit_manifest.json
   git commit -m "data: Hugging Face 이미지 저장소 연결" && git push
   ```

3. 새 clone 에서 확인한다:

   ```bash
   python scripts/download_data.py --val_only     # 200/200 MD5 일치
   python scripts/self_check.py
   ```

## 확인 기준

`download_data.py` 는 받은 이미지마다 `manifests/val_manifest.csv`, `manifests/train_manifest.csv` 의 MD5 와 비교한다.
하나라도 다르면 종료 코드 1 이다. 올린 파일이 키트 원본과 바이트 단위로 같아야 한다 (다시 인코딩하거나 크기를 바꾸지 않는다).
