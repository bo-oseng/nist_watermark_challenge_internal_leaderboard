"""팀원용 디코더 템플릿 (decoder-only adapter).

이 파일 하나만 복사해서 내 모델에 맞게 고치면 된다. 임베딩은 벤치가 하지 않는다.
내 임베딩 코드로 NIST 제출 폴더를 먼저 만들고, 벤치는 그 폴더를 읽어 공격을 만든 뒤
이 파일의 디코더를 부른다.

실행 예 (벤치 폴더에서):
    PY=/path/to/python          # torch, opencv, kornia, lpips, scikit-image 가 있는 환경
    $PY scripts/run_bench.py \
        --submission_dir /path/to/my_submission \
        --adapter /path/to/my_decoder.py:MyDecoder \
        --adapter_kwargs '{"weights": "/path/to/my_decoder.pt"}' \
        --gpus auto --workers auto

먼저 모델 없이 파이프라인만 확인하려면 (점수는 무작위, 순위에 쓰지 않는다):
    --adapter scripts/adapters/decoder_template.py:MyDecoder --adapter_kwargs '{"dummy": true}'

파일 위치:
  * 아무 곳에 두어도 된다. --adapter 에 "파일 경로:클래스 이름"을 적는다.
  * 벤치의 scripts/ 폴더가 import 경로에 있으므로 `from adapters.base import ...` 가 항상 된다.
    상대 import (`from .base import ...`)는 쓰지 않는다.
  * 이 파일이 있는 폴더도 import 경로 끝에 붙는다. 같은 폴더의 내 모델 코드
    (예: my_model.py)를 `from my_model import Net` 으로 불러올 수 있다.
"""

from typing import List, Sequence

import numpy as np

from adapters.base import BaseWatermarkAdapter, DecodeOutput, bits_to_str, clip_unit


class MyDecoder(BaseWatermarkAdapter):
    """내 디코더. 클래스 이름은 바꿔도 된다 (--adapter 의 ':' 뒤 이름과 같게)."""

    def __init__(self, device: str = "cuda", weights: str = "", dummy: bool = False, **kwargs):
        """모델 가중치를 한 번만 불러온다. 이미지마다 다시 불러오지 않는다.

        Args:
            device: 벤치가 --device 값(기본 "cuda")을 자동으로 넣는다.
                --gpus 로 여러 GPU를 쓰면 프로세스마다 GPU가 하나만 보인다. 그래서 "cuda"가 곧 그 GPU다.
                "cuda:3" 처럼 번호를 직접 쓰지 않는다.
            weights: --adapter_kwargs '{"weights": "..."}' 로 넘긴 내 체크포인트 경로.
            dummy: True면 모델 없이 무작위 점수를 낸다 (파이프라인 확인용).
            **kwargs: --adapter_kwargs 의 나머지 키가 여기로 온다 (예: {"img_size": 512}).
                생성자 인자에 dec_batch 를 적으면 --dec_batch 값도 자동으로 들어온다.
        """
        self.dummy = bool(dummy)
        self.options = kwargs
        if self.dummy:
            self.rng = np.random.default_rng(0)
            return
        if not weights:
            raise ValueError('decoder_template: --adapter_kwargs \'{"weights": "/path/to/ckpt"}\' 를 주거나, '
                             '확인용이면 \'{"dummy": true}\' 를 준다')

        # TODO: 내 모델을 불러온다. 예 (PyTorch):
        # import torch
        # self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        # self.model = MyNet()
        # self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        # self.model.eval().to(self.device)
        raise NotImplementedError("decoder_template: __init__ 의 TODO 를 내 모델 불러오기 코드로 바꾼다")

    # ------------------------------------------------------------------ 내 모델을 부르는 곳
    def _predict(self, img_rgb_u8: np.ndarray, payload_length: int):
        """이미지 한 장 -> (검출 점수, 비트 배열, 비트 신뢰도). 내 모델 코드로 바꾸는 곳은 여기뿐이다.

        입력 img_rgb_u8:
          * numpy uint8 배열, 모양 (H, W, 3), 채널 순서 RGB (OpenCV 의 BGR 이 아니다).
          * H, W 는 공격마다 다르다. 160 px 썸네일부터 8000 px 확대까지, 크롭·패딩·회전·종횡비 변경이 있다.
            내 모델 입력 크기가 고정이면 여기서 직접 resize 한다.
          * 쓰기 가능한 복사본이다. 제자리 수정해도 다른 공격에 영향이 없다.

        반환:
          * score: 워터마크가 있을 가능성. 클수록 "있다". 아무 실수여도 decode_image 가 [0, 1]로 자른다.
          * bits: 길이 payload_length 의 0/1 (또는 확률, 로짓 부호) 배열. payload_length == 0 이면 무시된다.
          * confidence: 추출한 비트를 얼마나 믿는지 [0, 1]. 모르면 score 를 그대로 써도 된다.
        """
        if self.dummy:
            score = float(self.rng.random())
            bits = self.rng.integers(0, 2, size=payload_length)
            return score, bits, float(self.rng.random())

        # TODO: 예 (PyTorch, 256x256 입력 모델):
        # import torch, torch.nn.functional as F
        # x = torch.from_numpy(img_rgb_u8).to(self.device).permute(2, 0, 1)[None].float().div(255)
        # x = F.interpolate(x, size=(256, 256), mode="bilinear", antialias=True, align_corners=False)
        # with torch.inference_mode():
        #     det_logit, bit_logits = self.model(x)              # (1,), (1, 256)
        # z = bit_logits[0, :payload_length].float().cpu().numpy()
        # return torch.sigmoid(det_logit).item(), (z > 0), float(1 / (1 + np.exp(-np.abs(z))).mean()) if payload_length else 0.0
        raise NotImplementedError("decoder_template: _predict() 를 내 모델 코드로 바꾼다")

    # ------------------------------------------------------------------ 벤치가 부르는 메서드
    def decode_image(self, img_rgb_u8: np.ndarray, payload_length: int) -> DecodeOutput:
        """필수. 이미지 한 장을 디코딩해 DecodeOutput 을 돌려준다.

        payload_length 는 0, 64, 256 중 하나다. 정답 payload 는 디코더에 절대 주지 않는다.

        점수 규칙 (어기면 eval_submission.py 가 어느 공격·이미지인지 알려 주며 멈춘다):
          * detection_score: [0, 1] 안의 유한한 실수 (NaN, inf 금지). 클수록 워터마크가 있다.
          * 0-bit (payload_length == 0): extracted_payload = "", payload_score = None.
          * 64/256-bit: extracted_payload = 길이가 정확히 payload_length 인 '0'/'1' 문자열,
            payload_score = [0, 1] 안의 유한한 실수.
          * 검출 임계값 τ 하나를 0/64/256-bit 음성(워터마크 없는 원본 + 같은 공격) 전체에 같이 쓴다.
            길이마다 점수 척도가 다르면 한 길이의 음성이 τ를 끌어올려 다른 길이의 TPR이 떨어진다.
            세 길이에서 같은 의미의 점수를 낸다.
          * 벤치는 워터마크 없는 원본에도 공격을 걸어 이 메서드를 부른다 (음성). 거기서는 점수가 낮아야 한다.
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
        """선택. GPU를 묶어 쓰고 싶을 때만 고친다. 기본은 decode_image 를 한 장씩 부른다.

        * 한 번에 최대 --dec_batch 장(기본 32)이 온다. 크기가 서로 다른 이미지가 섞여 온다.
          모델 입력 크기로 각각 resize 한 뒤 쌓으면 한 번에 돌릴 수 있다.
        * payload_lengths[i] 가 imgs_rgb_u8[i] 의 길이다. 결과도 같은 순서, 같은 개수로 돌려준다.
        * 음성(원본) 이미지는 decode_unwatermarked_all_lengths() 로 온다. 기본 구현은 이 메서드를
          길이 0/64/256 마다 한 번씩 부른다. 백본 출력을 길이마다 다시 계산할 필요가 없으면
          그 메서드도 고쳐서 GPU 일을 1/3로 줄일 수 있다 (adapters/base.py 의 기본 구현 참고).
        """
        return [self.decode_image(img, length) for img, length in zip(imgs_rgb_u8, payload_lengths)]

    # metadata() 와 embed_image() 는 구현하지 않는다.
    #   * 팀 이름·모델 이름은 내 submission.xml 의 teamName, model 등에서 가져온다.
    #   * 이 어댑터로 embed_submission.py 를 부르면 "decoder-only" 오류가 난다 (의도된 동작).
