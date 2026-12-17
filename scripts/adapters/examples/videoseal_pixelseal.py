"""실제로 돌아가는 예제: videoseal 패키지의 PixelSeal (256-bit) 모델을 키트에 연결한다.

이 파일은 full adapter 다. 임베딩(embed_image)과 디코딩(decode_image, decode_batch)을 모두 한다.
그래서 아래 두 흐름을 모두 시험할 수 있다.
(videoseal 을 pip 로 설치하지 않았으면 명령 앞에 PYTHONPATH=~/videoseal 을 붙인다.)

  # 1) 임베딩만: NIST 제출 폴더를 만든다 (0/64/256-bit 모두, 3장)
  python scripts/embed_submission.py --out_dir ~/pixelseal_sub --limit_imgs 3 \
      --adapter scripts/adapters/examples/videoseal_pixelseal.py:PixelSealAdapter \
      --adapter_kwargs '{"ckpt": "/path/to/pixelseal.pth"}' --gpus auto --max_gpus 1

  # 2) 그 폴더를 평가한다 (--submission_dir, 같은 클래스를 디코더로 쓴다)
  python scripts/run_bench.py --submission_dir ~/pixelseal_sub --limit_imgs 3 --limit_settings 10 \
      --adapter scripts/adapters/examples/videoseal_pixelseal.py:PixelSealAdapter \
      --adapter_kwargs '{"ckpt": "/path/to/pixelseal.pth"}' --gpus auto --max_gpus 1 --workers auto

준비 (자세한 것은 디코더_작성_가이드.md 9장):
  git clone https://github.com/facebookresearch/videoseal.git ~/videoseal
  pip install omegaconf einops "timm==0.9.16" av pycocotools tqdm pandas
  # 설치: pip install -e ~/videoseal --no-deps  (pyproject.toml 이 없는 사본이면 대신 PYTHONPATH=~/videoseal)
  wget -P ~/ckpts/pixelseal/ https://dl.fbaipublicfiles.com/videoseal/pixelseal/checkpoint.pth   # Meta CDN, 약 1.2 GB

가중치:
  * "ckpt" 에 PixelSeal 체크포인트(.pth) 경로를 준다 (위 wget 으로 받은 checkpoint.pth). 인터넷 없이 로컬 파일만 읽는다.
  * "ckpt" 를 비우면 videoseal.load("pixelseal") 을 부른다. 이것은 인터넷에서 체크포인트를 내려받는다.
  * videoseal 을 저장소에서 설치(pip install -e)했으면 configs/attenuation.yaml 을 못 찾을 수 있다.
    이 파일이 알아서 찾는다. 그래도 못 찾으면 "attenuation_config" 로 경로를 준다.

payload 길이 처리 (이 예제의 핵심):
  PixelSeal 은 언제나 256 bit 를 넣고 256 bit 를 꺼낸다. 길이를 바꿀 수 없다.
  그래서 키트의 길이(0 / 64 / 256)를 이렇게 맞춘다.
    * 256-bit: 메시지 256 bit 를 그대로 넣는다. 꺼낸 256 bit 를 그대로 돌려준다.
    * 64-bit : 앞 64 bit 에 메시지를 넣는다. 뒤 192 bit 는 고정 키(KEY_256 의 뒷부분)로 채운다.
               꺼낼 때는 앞 64 bit 만 돌려준다.
    * 0-bit  : 메시지가 없다. 256 bit 모두 고정 키(KEY_256)로 채운다.
               디코더는 검출 점수만 낸다. extracted_payload = "", payload_score = None.
  검출 점수는 세 길이 모두 같은 방법(256 bit 전체의 평균 확신도)으로 계산한다.
  키트는 τ 하나를 세 길이에 같이 쓰기 때문에, 점수의 뜻이 길이마다 같아야 한다.
  (개선 아이디어: 0/64-bit 은 고정 키와 얼마나 맞는지로 더 강한 검출 점수를 만들 수 있다.
   그때는 256-bit 점수와 척도가 달라지지 않게 조심한다.)

이 예제는 구조를 보여 주는 것이 목적이다. 점수 튜닝은 하지 않았다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from adapters.base import (
    BaseWatermarkAdapter, DecodeOutput, bits_to_str, clip_unit, sanitize_metadata, str_to_bits, validate_payload,
)

NBITS = 256                       # PixelSeal 의 고정 비트 수
KEY_SEED = 20261216               # 고정 키 시드. 임베딩과 디코딩이 같은 키를 써야 한다
KEY_256 = np.random.default_rng(KEY_SEED).integers(0, 2, size=NBITS).astype(np.uint8)


def model_message(payload_length: int, payload_bits: str) -> np.ndarray:
    """키트의 메시지(0/64/256 bit) -> PixelSeal 에 넣을 256 bit.

    앞 payload_length bit = 메시지, 나머지 = KEY_256 의 같은 위치 값.
    """
    message = KEY_256.copy()
    if payload_length:
        message[:payload_length] = str_to_bits(payload_bits)
    return message


class PixelSealAdapter(BaseWatermarkAdapter):
    """videoseal PixelSeal (256-bit) 을 감싼 full adapter."""

    def __init__(self, ckpt: str = "", device: str = "cuda", attenuation_config: str = "",
                 team_name: str = "MyTeam"):
        """모델을 한 번만 불러온다.

        Args:
            ckpt: PixelSeal 체크포인트 경로. 비우면 videoseal.load("pixelseal") (인터넷 필요).
            device: 키트가 --device 값을 넣는다. --gpus 로 나누면 프로세스마다 GPU 하나만 보인다.
            attenuation_config: videoseal 의 configs/attenuation.yaml 경로 (못 찾을 때만).
            team_name: submission.xml 의 teamName.
        """
        import torch

        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.ckpt = ckpt
        self.team_name = team_name
        self.model = self._load(ckpt, attenuation_config).eval().to(self.device)  # eval(): 무작위 동작 끄기
        self.img_size = int(self.model.img_size)  # 디코더 입력 크기 (256)

    @staticmethod
    def _load(ckpt: str, attenuation_config: str):
        import videoseal

        if not ckpt:
            return videoseal.load("pixelseal")  # 인터넷에서 내려받는다
        from omegaconf import OmegaConf
        from videoseal.utils.cfg import setup_model

        if not Path(ckpt).expanduser().is_file():
            raise FileNotFoundError(f"PixelSeal checkpoint not found: {ckpt}")
        package = Path(videoseal.__file__).resolve().parent
        config = OmegaConf.load(package / "cards" / "pixelseal.yaml")   # 모델 구조 정보
        candidates = [attenuation_config, package / "configs/attenuation.yaml",
                      package.parent / "configs/attenuation.yaml"]
        found = next((Path(c) for c in candidates if c and Path(c).is_file()), None)
        if found is None:
            raise FileNotFoundError('videoseal configs/attenuation.yaml not found; pass '
                                    '--adapter_kwargs \'{"attenuation_config": "/path/to/attenuation.yaml"}\'')
        config.args.attenuation_config = str(found)
        return setup_model(config, str(Path(ckpt).expanduser()))

    # ------------------------------------------------------------------ 제출 정보
    def metadata(self) -> Dict[str, str]:
        # 어떤 가중치로 만든 결과인지 남긴다: model 에 체크포인트 파일 이름을 넣는다.
        ckpt_name = Path(self.ckpt).name if self.ckpt else "pixelseal(download)"
        return sanitize_metadata({
            "teamName": self.team_name, "trainingData": "videoseal pretrained", "priority": 1,
            "trained": "F", "desc": f"kit example: videoseal PixelSeal 256-bit, ckpt {ckpt_name}",
            "link": "https://github.com/facebookresearch/videoseal", "model": "videoseal_pixelseal_v1",
        })

    # ------------------------------------------------------------------ 임베딩
    def embed_image(self, img_rgb_u8: np.ndarray, payload_length: int, payload_bits: str) -> np.ndarray:
        torch = self.torch
        bits = validate_payload(payload_length, payload_bits)
        message = torch.from_numpy(model_message(payload_length, bits)).float()[None].to(self.device)
        x = torch.from_numpy(np.ascontiguousarray(img_rgb_u8)).to(self.device).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            # is_video=False: 이미지 한 장. PixelSeal 이 256x256 에서 워터마크를 만들고 원본 크기로 키워 더한다.
            marked = self.model.embed(x, message, is_video=False)["imgs_w"]
        marked = (marked.clamp(0, 1) * 255).round().to(torch.uint8)
        return marked[0].permute(1, 2, 0).cpu().numpy()   # 같은 (H, W, 3) uint8 RGB

    # ------------------------------------------------------------------ 디코딩
    def _logits(self, imgs_rgb_u8: Sequence[np.ndarray]) -> np.ndarray:
        """이미지 여러 장 -> 비트 로짓 (N, 256). 크기가 달라도 된다: 한 장씩 256x256 으로 줄여서 쌓는다."""
        torch = self.torch
        F = torch.nn.functional
        small = []
        for img in imgs_rgb_u8:
            x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None].float() / 255
            # 8000 px 이미지도 온다. GPU 에서 바로 줄이고, 큰 텐서는 곧바로 버린다.
            small.append(F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear",
                                       align_corners=False, antialias=True))
            del x
        with torch.no_grad():
            preds = self.model.detect(torch.cat(small), is_video=False)["preds"]   # (N, 1+256, ...)
        preds = preds.reshape(preds.shape[0], preds.shape[1], -1).mean(-1)     # 공간 축이 있으면 평균
        # preds[:, 0] 은 PixelSeal 의 검출 채널인데 학습되지 않아 쓰지 않는다. 비트 로짓만 쓴다.
        return preds[:, 1:].float().cpu().numpy()

    @staticmethod
    def _to_output(z: np.ndarray, payload_length: int) -> DecodeOutput:
        """비트 로짓 256개 -> DecodeOutput.

        확신도 = sigmoid(|z|), 0.5(모름) ~ 1(확실). 2 * 확신도 - 1 로 [0, 1] 에 펴 준다.
          * detection_score: 256 bit 전체 확신도. 워터마크가 없으면 0 근처, 있으면 1 근처.
            길이와 상관없이 같은 방법이다 (τ 를 같이 쓰기 때문).
          * payload_score: 메시지 비트(앞 payload_length 개)의 확신도.
        """
        confidence = 1.0 / (1.0 + np.exp(-np.abs(z.astype(np.float64))))
        detection = clip_unit(2.0 * confidence.mean() - 1.0)
        if payload_length == 0:
            return DecodeOutput(extracted_payload="", detection_score=detection, payload_score=None)
        payload = bits_to_str(z[:payload_length] > 0)             # 앞 payload_length bit 가 메시지
        return DecodeOutput(extracted_payload=payload, detection_score=detection,
                            payload_score=clip_unit(2.0 * confidence[:payload_length].mean() - 1.0))

    def decode_batch(self, imgs_rgb_u8: Sequence[np.ndarray], payload_lengths: Sequence[int]) -> List[DecodeOutput]:
        logits = self._logits(imgs_rgb_u8)
        return [self._to_output(z, length) for z, length in zip(logits, payload_lengths)]

    def decode_image(self, img_rgb_u8: np.ndarray, payload_length: int) -> DecodeOutput:
        return self.decode_batch([img_rgb_u8], [payload_length])[0]

    def decode_unwatermarked_all_lengths(self, imgs_rgb_u8: Sequence[np.ndarray],
                                         lengths: Sequence[int] = (0, 64, 256)) -> Dict[int, List[DecodeOutput]]:
        # 원본(음성)은 모든 길이로 해석해야 한다. 네트워크는 한 번만 돌리고, 길이별 해석만 따로 한다.
        logits = self._logits(imgs_rgb_u8)
        return {length: [self._to_output(z, length) for z in logits] for length in lengths}
