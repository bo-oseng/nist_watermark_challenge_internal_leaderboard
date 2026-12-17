"""팀원용 임베딩 + 디코더 템플릿 (full adapter).

이 파일 하나를 복사해서 내 모델에 맞게 고친다. 벤치가 대신 해 주는 일:
  * 어떤 이미지에 어떤 메시지를 넣을지 고른다 (inputs/instructions.xml 그대로).
  * 내 embed_image() 결과를 무손실 WebP로 저장한다.
  * NIST 제출 폴더와 inputs/submission.xml 을 만든다. 공식 validator 로 검사한다.
  * 공격 180종을 메모리에서 만들고, 내 decode_image() 를 불러 채점한다.

내가 고칠 곳은 세 군데다:
  1. __init__   : 내 모델 가중치를 한 번 불러온다.
  2. _embed     : 이미지 한 장 + 비트 -> 워터마크 이미지 한 장.
  3. _predict   : 이미지 한 장 -> (검출 점수, 비트, 비트 신뢰도).
그리고 metadata() 의 팀 이름·모델 이름을 바꾼다.

실행 예 (키트 폴더에서):
    # 1) 모델 없이 파이프라인만 확인 (dummy). 점수는 무작위다. 순위에 쓰지 않는다.
    python scripts/run_bench.py --tag dummy_check \
        --adapter scripts/adapters/embed_template.py:MyEmbedder --adapter_kwargs '{"dummy": true}' \
        --payload_lengths 256 --limit_imgs 3 --limit_settings 10 --gpus auto --workers auto

    # 2) 내 모델로 전체 평가 (임베딩 + 공격 + 채점을 한 번에).
    #    --payload_lengths 를 빼면 0,64,256 모두. 256 만: --payload_lengths 256 (64, 0 도 된다)
    python scripts/run_bench.py --tag my_model_256 --mode all --payload_lengths 256 \
        --adapter ~/my_embedder.py:MyEmbedder --adapter_kwargs '{"weights": "/path/to/ckpt.pt"}' \
        --gpus auto --workers auto

    # 임베딩만 따로 (NIST 제출 폴더만 만든다)
    python scripts/embed_submission.py --out_dir ~/my_submission --payload_lengths 256 \
        --adapter ~/my_embedder.py:MyEmbedder --adapter_kwargs '{"weights": "/path/to/ckpt.pt"}' --gpus auto

다른 방법: 임베딩을 내 코드로 직접 해도 된다. 그때는 NIST 제출 폴더를 내 코드로 만들고
(참고서.md 8.3 의 예제 코드), 디코더만 adapters/decoder_template.py 로 쓴다.
    python scripts/run_bench.py --submission_dir ~/my_submission \
        --adapter ~/my_decoder.py:MyDecoder --adapter_kwargs '{"weights": "..."}' --gpus auto --workers auto

파일 위치:
  * 아무 곳에 두어도 된다. --adapter 에 "파일 경로:클래스 이름"을 적는다.
  * 키트의 scripts/ 폴더가 import 경로에 있으므로 `from adapters.base import ...` 가 항상 된다.
  * 이 파일이 있는 폴더도 import 경로 끝에 붙는다. 같은 폴더의 내 모델 코드
    (예: my_model.py)를 `from my_model import Net` 으로 불러올 수 있다.
"""

from typing import List, Sequence
import zlib

import numpy as np

from adapters.base import (
    BaseWatermarkAdapter, DecodeOutput, bits_to_str, clip_unit, sanitize_metadata, str_to_bits, validate_payload,
)


class MyEmbedder(BaseWatermarkAdapter):
    """내 임베더 + 디코더. 클래스 이름은 바꿔도 된다 (--adapter 의 ':' 뒤 이름과 같게)."""

    def __init__(self, device: str = "cuda", weights: str = "", dummy: bool = False,
                 team_name: str = "MyTeam", model_name: str = "MyModel_v1", **kwargs):
        """모델 가중치를 한 번만 불러온다. 이미지마다 다시 불러오지 않는다.

        Args:
            device: 벤치가 --device 값(기본 "cuda")을 자동으로 넣는다.
                --gpus 로 여러 GPU를 쓰면 프로세스마다 GPU가 하나만 보인다. 그래서 "cuda"가 곧 그 GPU다.
                "cuda:3" 처럼 번호를 직접 쓰지 않는다.
            weights: --adapter_kwargs '{"weights": "..."}' 로 넘긴 내 체크포인트 경로.
            dummy: True면 모델 없이 돈다 (파이프라인 확인용).
                임베딩: 픽셀 256개의 맨 아래 비트만 바꾼다 (메시지로 정해지는 아주 작은 변화).
                디코딩: 무작위 점수와 무작위 비트를 낸다.
            team_name, model_name: submission.xml 에 들어갈 이름. --adapter_kwargs 로도 바꿀 수 있다.
            **kwargs: --adapter_kwargs 의 나머지 키가 여기로 온다 (예: {"strength": 1.0}).
                생성자 인자에 dec_batch 를 적으면 --dec_batch 값도 자동으로 들어온다.
        """
        self.dummy = bool(dummy)
        self.team_name = team_name
        self.model_name = model_name
        self.options = kwargs
        if self.dummy:
            self.rng = np.random.default_rng(0)
            return
        if not weights:
            raise ValueError('embed_template: --adapter_kwargs \'{"weights": "/path/to/ckpt"}\' 를 주거나, '
                             '확인용이면 \'{"dummy": true}\' 를 준다')

        # TODO: 내 모델을 불러온다. 예 (PyTorch):
        # import torch
        # self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        # self.encoder, self.decoder = MyEncoder(), MyDecoder()
        # state = torch.load(weights, map_location="cpu")
        # self.encoder.load_state_dict(state["encoder"]); self.decoder.load_state_dict(state["decoder"])
        # self.encoder.eval().to(self.device); self.decoder.eval().to(self.device)
        raise NotImplementedError("embed_template: __init__ 의 TODO 를 내 모델 불러오기 코드로 바꾼다")

    # ------------------------------------------------------------------ 제출 정보
    def metadata(self):
        """submission.xml 의 팀·모델 정보. 7개 키가 모두 있어야 한다.

        * trainingData: 학습에 쓴 데이터 이름 (예: "nist_bench_kit train").
        * trained: 내 데이터로 학습했으면 "T", 아니면 "F".
        * sanitize_metadata() 가 XML 에 안전한 글자만 남긴다.
        """
        return sanitize_metadata({
            "teamName": self.team_name, "trainingData": "nist_bench_kit train", "priority": 1,
            "trained": "T", "desc": "dummy pipeline check" if self.dummy else "my watermark model",
            "link": "internal", "model": "dummy" if self.dummy else self.model_name,
        })

    # ------------------------------------------------------------------ 임베딩 (내 모델을 부르는 곳 1)
    def _embed(self, img_rgb_u8: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """이미지 한 장 + 비트 -> 워터마크 이미지 한 장. 내 임베딩 코드로 바꾸는 곳은 여기뿐이다.

        입력:
          * img_rgb_u8: numpy uint8, 모양 (H, W, 3), RGB. 원본 해상도 그대로 온다 (0.4~4.2 MP).
          * bits: 0/1 이 든 numpy uint8 배열. 길이는 0, 64, 256 중 하나다.
            길이 0 은 "0-bit" topic 이다. 메시지 없이 "워터마크가 있다"는 표시만 넣는다.
            내 모델이 고정 길이(예: 256)만 받으면 여기서 채우거나 ECC 로 늘린다.
            그 변환은 _predict 에서 거꾸로 풀어 같은 길이의 비트를 돌려준다.
        반환:
          * 입력과 같은 (H, W, 3) uint8 RGB. 해상도를 바꾸지 않는다.
        """
        if self.dummy:
            # 메시지로 정해지는 작은 변화: 픽셀 256개의 R 채널 맨 아래 비트를 뒤집는다 (PSNR 약 70 dB 이상).
            seed = zlib.crc32(bits.tobytes() + bytes(str(img_rgb_u8.shape), "ascii"))
            rng = np.random.default_rng(seed)
            h, w = img_rgb_u8.shape[:2]
            ys, xs = rng.integers(0, h, size=256), rng.integers(0, w, size=256)
            out = img_rgb_u8.copy()
            out[ys, xs, 0] ^= 1
            return out

        # TODO: 예 (PyTorch, 256x256 에서 잔차를 만들어 원본 크기로 키우는 모델):
        # import torch, torch.nn.functional as F
        # x = torch.from_numpy(img_rgb_u8).to(self.device).permute(2, 0, 1)[None].float().div(255)
        # m = torch.from_numpy(bits.astype(np.float32)).to(self.device)[None]
        # with torch.inference_mode():
        #     small = F.interpolate(x, size=(256, 256), mode="bilinear", antialias=True, align_corners=False)
        #     residual = self.encoder(small, m)
        #     residual = F.interpolate(residual, size=x.shape[-2:], mode="bilinear", align_corners=False)
        #     y = (x + residual).clamp(0, 1)
        # return (y[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        raise NotImplementedError("embed_template: _embed() 를 내 임베딩 코드로 바꾼다")

    def embed_image(self, img_rgb_u8: np.ndarray, payload_length: int, payload_bits: str) -> np.ndarray:
        """벤치가 topic 마다 부른다. 고치지 않아도 된다.

        * payload_bits: 0-bit 이면 "", 아니면 길이 payload_length 의 '0'/'1' 문자열.
          inputs/instructions.xml (= inputs/payloads_nist_bench.csv) 의 비트 그대로 온다.
        * 결과는 같은 크기의 uint8 RGB 여야 한다. 아니면 embed_submission.py 가 topic 이름과 함께 멈춘다.
        """
        bits = validate_payload(payload_length, payload_bits)
        bit_array = str_to_bits(bits) if bits else np.zeros(0, dtype=np.uint8)
        marked = np.asarray(self._embed(img_rgb_u8, bit_array))
        if marked.dtype != np.uint8:
            marked = np.clip(np.rint(marked), 0, 255).astype(np.uint8)
        return marked

    # ------------------------------------------------------------------ 디코딩 (내 모델을 부르는 곳 2)
    def _predict(self, img_rgb_u8: np.ndarray, payload_length: int):
        """이미지 한 장 -> (검출 점수, 비트 배열, 비트 신뢰도). decoder_template.py 의 _predict 와 같다.

        입력 img_rgb_u8:
          * numpy uint8 배열, 모양 (H, W, 3), RGB. 크기는 공격마다 다르다
            (160 px 썸네일 ~ 8000 px 확대, 크롭·패딩·회전·종횡비 변경). 필요하면 여기서 resize 한다.
          * 쓰기 가능한 복사본이다.
        반환:
          * score: 워터마크가 있을 가능성. 클수록 "있다". decode_image 가 [0, 1]로 자른다.
          * bits: 길이 payload_length 의 0/1 (또는 확률) 배열. payload_length == 0 이면 무시된다.
          * confidence: 비트를 얼마나 믿는지 [0, 1]. 모르면 score 를 그대로 써도 된다.
        """
        if self.dummy:
            score = float(self.rng.random())
            bits = self.rng.integers(0, 2, size=payload_length)
            return score, bits, float(self.rng.random())

        # TODO: 예 (PyTorch, 256x256 입력 디코더):
        # import torch, torch.nn.functional as F
        # x = torch.from_numpy(img_rgb_u8).to(self.device).permute(2, 0, 1)[None].float().div(255)
        # x = F.interpolate(x, size=(256, 256), mode="bilinear", antialias=True, align_corners=False)
        # with torch.inference_mode():
        #     det_logit, bit_logits = self.decoder(x)            # (1,), (1, 256)
        # z = bit_logits[0, :payload_length].float().cpu().numpy()
        # return torch.sigmoid(det_logit).item(), (z > 0), float(1 / (1 + np.exp(-np.abs(z))).mean()) if payload_length else 0.0
        raise NotImplementedError("embed_template: _predict() 를 내 디코더 코드로 바꾼다")

    def decode_image(self, img_rgb_u8: np.ndarray, payload_length: int) -> DecodeOutput:
        """벤치가 공격된 이미지마다 부른다. 고치지 않아도 된다.

        점수 규칙 (어기면 eval_submission.py 가 어느 공격·이미지인지 알려 주며 멈춘다):
          * detection_score: [0, 1] 안의 유한한 실수. 클수록 워터마크가 있다.
          * 0-bit: extracted_payload = "", payload_score = None.
          * 64/256-bit: 길이가 정확히 payload_length 인 '0'/'1' 문자열과 [0, 1] 점수.
          * 임계값 τ 하나를 0/64/256-bit 음성 전체에 같이 쓴다. 세 길이에서 점수 척도를 맞춘다.
          * 정답 payload 는 디코더에 절대 주지 않는다.
        """
        score, bits, confidence = self._predict(img_rgb_u8, payload_length)
        if payload_length == 0:
            return DecodeOutput(extracted_payload="", detection_score=clip_unit(score), payload_score=None)
        payload = bits_to_str(np.asarray(bits).reshape(-1)[:payload_length])  # 값 > 0.5 이면 '1'
        if len(payload) != payload_length:
            raise ValueError(f"decoder returned {len(payload)} bits for a {payload_length}-bit topic")
        return DecodeOutput(extracted_payload=payload, detection_score=clip_unit(score),
                            payload_score=clip_unit(confidence))

    def decode_batch(self, imgs_rgb_u8: Sequence[np.ndarray], payload_lengths: Sequence[int]) -> List[DecodeOutput]:
        """선택. GPU 배치로 빠르게 하고 싶을 때만 고친다 (decoder_template.py 설명 참고).

        한 번에 최대 --dec_batch 장(기본 32)이 온다. 크기가 서로 다른 이미지가 섞여 온다.
        """
        return [self.decode_image(img, length) for img, length in zip(imgs_rgb_u8, payload_lengths)]
