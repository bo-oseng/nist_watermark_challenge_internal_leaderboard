# train split 메타데이터

- 위치: 키트의 `train/` 폴더 (원래 서버의 벤치에서 그대로 복사)

> **키트 메모**: `<origin_bench>`, `<origin>`, `<origin_datasets>` 로 시작하는 경로는 이 데이터를 만든 원래 서버의 위치다. 키트에는 그 파일이 없다. 출처 기록으로만 남겼다. `scripts/build_bench.py` 도 원본 데이터가 필요해서 키트에 넣지 않았다.

- 작성일: 2026-12-16 (이미지와 manifest는 변경하지 않고 기존 파일에서 정리함)

## 1. 용도

NIST GenAI 2026 Phase 1 (Post-Hoc Image Watermarking) 내부 벤치마크의 **학습용** 이미지 1,600장이다. 팀원 워터마크 모델의 학습과 튜닝에 쓴다. 평가에는 `val/`을 쓴다. 이 폴더의 이미지는 `val/`과 겹치지 않는다 (아래 5절).

## 2. 구성

| 폴더 | 장 수 | 원본 데이터셋 | 파일 이름 규칙 |
|---|---:|---|---|
| `Camera_Capture/` | 800 | DIV2K_train_HR | `div2k_<원본 이름>` (예: `0001.png` → `div2k_0001.png`) |
| `Synthetic/` | 800 | dalle3_pool | 원본 이름 그대로 (예: `dalle3_00016.png`) |
| 합계 | 1,600 | | 모두 PNG, 원본의 바이트 단위 복사 (`shutil.copy2`) |

## 3. 원본 데이터셋

| 카테고리 | 데이터셋 | 출처 | 서버 원본 경로 | 원본 풀 크기 |
|---|---|---|---|---:|
| Camera_Capture | DIV2K_train_HR | DIV2K (NTIRE 2017 초해상도 챌린지) 학습 HR 세트, https://data.vision.ee.ethz.ch/cvl/DIV2K/ . 서버에 있던 공용 사본을 사용 | `<origin_datasets>/DIV2K/DIV2K_train_HR` | 800 (0001–0800) |
| Synthetic | dalle3_pool | HuggingFace `OpenDatasets/dalle-3-dataset` 의 parquet 67개 (`train-000xx-of-00067-*.parquet`) 전체를 PNG로 푼 풀. 파일별 shard·row는 `<origin>/data/dalle3_pool/metadata.csv` 에 있음 | `<origin>/data/dalle3_pool/images` | 18,998 |

## 4. 추출 방법 (`scripts/build_bench.py`)

- 난수: `numpy.random.default_rng(20261211)` (`SPLIT_SEED`, `manifests/split_seed.json`의 `split_seed`). 아래 순서로 같은 생성기를 차례로 쓴다.
- 원본 목록: 각 폴더에서 확장자 `.png/.jpg/.jpeg/.webp` 파일을 이름순 정렬.
- Camera_Capture: `rng.choice(800, 800, replace=False)` → DIV2K_train_HR 800장 **전부**가 들어간다 (풀 크기와 뽑는 수가 같아 실제로는 무작위 선택이 아니다).
- 그다음 val Camera용 `rng.choice(100, 100)` 호출이 한 번 있다 (역시 전부 선택).
- Synthetic: `rng.permutation(18998)`의 앞 800개. 나머지 순열 뒤쪽에서 val Synthetic을 고른다. 그래서 train과 val의 dalle3 이미지는 서로 다르다.
- 복사 후 파일은 이름순으로 manifest에 기록했다.

## 5. 누수 검사

build_bench.py가 만들 때 한 검사:

1. val Camera_Capture 각 이미지의 MD5가 train MD5 집합에 없음을 assert.
2. val Synthetic 후보는 train MD5와 같거나, train 1,600장 중 하나와 dHash(64-bit, 9×8 그레이 bilinear 차분) Hamming 거리 ≤ 4이면 건너뜀. 1장이 건너뛰어졌다 (`skipped_near_or_exact_in_val_syn: 1`).
3. 복사본 MD5를 다시 계산: train 1,600개 고유, val 200개 고유, train∩val = 0.

주의: build_bench.py의 dHash 검사는 val **Synthetic** 후보에만 적용됐다. val Camera_Capture는 MD5만 검사했다.

2026-12-16 재확인 (manifest 기준, 이 문서 작성 시):

| 항목 | 결과 |
|---|---|
| train∩val MD5 겹침 | 0 |
| train∩val 원본 경로 겹침 | 0 |
| val Camera_Capture ↔ train 전체, dHash 최소 Hamming 거리 | 7 (≤4 인 것 0장) |
| val Synthetic ↔ train 전체, dHash 최소 Hamming 거리 | 5 (≤4 인 것 0장) |
| train 내부 MD5 고유 수 | 1,600 / 1,600 |

## 6. 해상도 (manifest의 w, h)

| 카테고리 | 장 수 | 너비 최소 / 중앙값 / 최대 | 높이 최소 / 중앙값 / 최대 | 서로 다른 크기 수 |
|---|---:|---|---|---:|
| Camera_Capture | 800 | 1116 / 2040 / 2040 | 648 / 1356 / 2040 | 94 |
| Synthetic | 800 | 519 / 1024 / 1792 | 519 / 1024 / 1792 | 12 |

## 7. 파일 무결성 확인 (2026-12-16)

- manifest에 적힌 1,600개 파일이 모두 디스크에 있음. 디스크의 이미지 1,600개가 모두 manifest에 있음. 누락·초과 0.
- 원본 경로(`orig_path`) 1,600개 모두 존재.
- 무작위 100장 (`random.Random(20261216).sample`)의 MD5와 크기를 다시 계산: 복사본 MD5 불일치 0, 원본 MD5 불일치 0, 크기 불일치 0.
- Synthetic 800장의 MD5가 dalle3_pool `metadata.csv`의 md5와 모두 일치. 800장은 67개 shard 전부에서 나왔다.

## 8. 메타데이터 CSV

`train/metadata.csv` (1,600행 + 헤더 1행, UTF-8). `manifests/train_manifest.csv`에서 만들었다.

| 열 | 뜻 |
|---|---|
| `filename` | 이 폴더 안의 새 파일 이름 |
| `rel_path` | 벤치 루트 기준 상대 경로 |
| `split`, `category` | `train`, `Camera_Capture`/`Synthetic` |
| `img_idx` | train에는 없음 (빈 칸). val에서만 씀 |
| `source_dataset` | `DIV2K_train_HR` 또는 `dalle3_pool` |
| `orig_filename`, `orig_path` | 원본 파일 이름과 전체 경로 |
| `w`, `h` | 픽셀 크기 |
| `md5` | 파일 MD5 (원본과 같음) |
| `dhash64` | 64-bit dHash (16진수) |
| `hf_shard`, `hf_row` | Synthetic만: HuggingFace parquet 파일 이름과 행 번호 |

관련 파일: `manifests/train_manifest.csv`, `manifests/split_seed.json`, `scripts/build_bench.py`.
