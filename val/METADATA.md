# val split 메타데이터

- 위치: 키트의 `val/` 폴더 (원래 서버의 벤치에서 그대로 복사)

> **키트 메모**: `<origin_bench>`, `<origin>`, `<origin_datasets>` 로 시작하는 경로는 이 데이터를 만든 원래 서버의 위치다. 키트에는 그 파일이 없다. 출처 기록으로만 남겼다. `scripts/build_bench.py` 도 원본 데이터가 필요해서 키트에 넣지 않았다.

- 작성일: 2026-12-16 (이미지와 manifest는 변경하지 않고 기존 파일에서 정리함)

## 1. 용도

NIST GenAI 2026 Phase 1 (Post-Hoc Image Watermarking) 내부 벤치마크의 **평가용** 이미지 200장이다. `--val_set nist_bench` (기본값)로 팀 모델을 같은 이미지, 같은 공격, 같은 채점으로 비교한다. 학습이나 튜닝에 쓰지 않는다.

- 각 이미지는 고정 번호 `img_idx` (0–199)를 가진다. 공격 무작위성은 `img_idx`와 `SPEC_SEED=20261211`로 정해진다.
- `inputs/instructions.xml`은 이 200장 × payload {0, 64, 256} = 600 topics다 (`manifests/val_topics.csv`, payload 난수 시드 2026121101).

## 2. 구성

| 폴더 | 장 수 | 원본 데이터셋 | 파일 이름 | img_idx |
|---|---:|---|---|---|
| `Camera_Capture/` | 100 | DIV2K_valid_HR | `001.png`–`100.png` (원본 `0801.png`–`0900.png` 순서 그대로) | 0–99 |
| `Synthetic/` | 100 | dalle3_pool (train과 다른 이미지) | `101.png`–`200.png` (원본 이름순) | 100–199 |
| 합계 | 200 | | 모두 PNG, 원본의 바이트 단위 복사 (`shutil.copy2`) | |

## 3. 원본 데이터셋

| 카테고리 | 데이터셋 | 출처 | 서버 원본 경로 | 원본 풀 크기 |
|---|---|---|---|---:|
| Camera_Capture | DIV2K_valid_HR | DIV2K (NTIRE 2017) 검증 HR 세트 (원 배포처 https://data.vision.ee.ethz.ch/cvl/DIV2K/ ). 이 사본은 HuggingFace Hub를 통해 `DIV2K_valid_HR.zip`으로 받았다 (`_downloads/.cache/huggingface/download/` 기록). `build_bench.py`/`split_seed.json`은 저장소를 `deepinv/DIV2K`로 적고 있다 | `<origin_bench>/_downloads/DIV2K_valid_HR` | 100 (0801–0900) |
| Synthetic | dalle3_pool | HuggingFace `OpenDatasets/dalle-3-dataset` 의 parquet 67개 전체를 PNG로 푼 풀. 파일별 shard·row는 `<origin>/data/dalle3_pool/metadata.csv` | `<origin>/data/dalle3_pool/images` | 18,998 (그중 train 800장 제외) |

## 4. 추출 방법 (`scripts/build_bench.py`)

- 난수: `numpy.random.default_rng(20261211)` (`SPLIT_SEED`). train과 같은 생성기를 이어서 쓴다.
- Camera_Capture: `rng.choice(100, 100, replace=False)` → DIV2K_valid_HR 100장 **전부**. 원본 이름순으로 정렬해 `001.png`부터 번호를 붙였다.
- Synthetic: `rng.permutation(18998)`의 앞 800개는 train. 801번째부터 차례로 후보를 보고, 아래 조건을 통과한 처음 100장을 고른다. 고른 뒤 원본 이름순으로 정렬해 `101.png`부터 번호를 붙였다.
  - MD5가 train 1,600장 또는 이미 고른 val 이미지와 같으면 제외.
  - train 1,600장 중 하나와 dHash Hamming 거리 ≤ 4이면 제외.
  - 제외된 후보: 1장 (`skipped_near_or_exact_in_val_syn: 1`).

## 5. 누수 검사

build_bench.py가 만들 때 한 검사:

1. val Camera_Capture MD5가 train MD5 집합에 없음을 assert.
2. val Synthetic은 위 4절의 MD5 + dHash(≤4) 조건으로 선택.
3. 복사 후 MD5 재계산: val 200개 고유, train 1,600개 고유, train∩val = 0.

주의: build_bench.py의 dHash 검사는 val **Synthetic**에만 적용됐다. val Camera_Capture는 MD5만 검사했다. 아래 재확인에서 Camera_Capture도 dHash 근접 중복이 없음을 확인했다.

2026-12-16 재확인 (manifest 기준):

| 항목 | 결과 |
|---|---|
| train∩val MD5 겹침 | 0 |
| train∩val 원본 경로 겹침 | 0 |
| val Camera_Capture ↔ train 전체, dHash 최소 Hamming 거리 | 7 (≤4 인 것 0장) |
| val Synthetic ↔ train 전체, dHash 최소 Hamming 거리 | 5 (≤4 인 것 0장) |
| val 내부 MD5 고유 수 | 200 / 200 |

## 6. 해상도 (manifest의 w, h)

| 카테고리 | 장 수 | 너비 최소 / 중앙값 / 최대 | 높이 최소 / 중앙값 / 최대 | 서로 다른 크기 수 |
|---|---:|---|---|---:|
| Camera_Capture | 100 | 1356 / 2040 / 2040 | 816 / 1356 / 2040 | 24 |
| Synthetic | 100 | 640 / 1024 / 1792 | 618 / 1024 / 1792 | 6 |

## 7. 파일 무결성 확인 (2026-12-16)

- manifest의 200개 파일이 모두 디스크에 있음. 디스크의 이미지 200개가 모두 manifest에 있음. 누락·초과 0.
- 200장 **전부** MD5와 크기를 다시 계산: 복사본 MD5 불일치 0, 원본(`orig_path`) MD5 불일치 0, 크기 불일치 0.
- Synthetic 100장의 MD5가 dalle3_pool `metadata.csv`의 md5와 모두 일치. 100장은 67개 shard 중 50개에서 나왔다.

## 8. 메타데이터 CSV

`val/metadata.csv` (200행 + 헤더 1행, UTF-8). `manifests/val_manifest.csv`에서 만들었다.

| 열 | 뜻 |
|---|---|
| `filename` | 이 폴더 안의 새 파일 이름 (`001.png`–`200.png`) |
| `rel_path` | 벤치 루트 기준 상대 경로 |
| `split`, `category` | `val`, `Camera_Capture`/`Synthetic` |
| `img_idx` | 고정 평가 번호 0–199 (`instructions.xml`, 공격 시드에 쓰임) |
| `source_dataset` | `DIV2K_valid_HR` 또는 `dalle3_pool` |
| `orig_filename`, `orig_path` | 원본 파일 이름과 전체 경로 |
| `w`, `h` | 픽셀 크기 |
| `md5` | 파일 MD5 (원본과 같음) |
| `dhash64` | 64-bit dHash (16진수) |
| `hf_shard`, `hf_row` | Synthetic만: HuggingFace parquet 파일 이름과 행 번호 |

관련 파일: `manifests/val_manifest.csv`, `manifests/val_topics.csv`, `manifests/split_seed.json`, `inputs/instructions.xml`, `scripts/build_bench.py`.
