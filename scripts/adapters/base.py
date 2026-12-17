"""Model-agnostic adapter interface for the NIST GenAI 2026 internal watermark benchmark.

[한국어 요약 — 이 파일이 규칙(계약)이다]
  만들 것: BaseWatermarkAdapter 를 상속한 클래스 하나.
  메서드:
    * decode_image(img, payload_length)            필수. 이미지 한 장 -> DecodeOutput
    * embed_image(img, payload_length, payload_bits) 벤치가 임베딩까지 할 때만 필수 (full adapter)
    * metadata()                                     embed_image 를 쓸 때 필수. 팀·모델 이름 7개 키
    * decode_batch(imgs, payload_lengths)            선택. GPU 배치로 빠르게. 기본은 decode_image 반복
    * decode_unwatermarked_all_lengths(imgs, lengths) 선택. 원본(음성)을 여러 길이로 한 번에 해석
  입력 이미지: numpy uint8, 모양 (H, W, 3), 채널 순서 RGB (BGR 아님).
    디코더에는 어떤 크기든 온다: 160 px ~ 약 8000 px, 크롭·패딩·회전·종횡비 변경.
  payload_length: 0, 64, 256 중 하나. payload_bits: 0-bit 이면 "", 아니면 그 길이의 '0'/'1' 문자열.
  embed_image 출력: 입력과 같은 (H, W, 3) uint8 RGB.
  decode 출력 DecodeOutput(extracted_payload, detection_score, payload_score):
    * detection_score: [0, 1] 의 유한한 실수. 클수록 "워터마크가 있다".
    * 0-bit: extracted_payload = "", payload_score = None (검출만 한다).
    * 64/256-bit: extracted_payload = 길이가 정확히 payload_length 인 '0'/'1' 문자열,
      payload_score = [0, 1] 의 유한한 실수 (비트를 얼마나 믿는지).
  채점: 실행 하나에서 τ(검출 기준선) 하나를 모든 길이의 음성에 같이 쓴다 (FPR 1%).
    그래서 0/64/256-bit 의 detection_score 척도를 맞춘다.
  금지: 디코더는 정답 payload 를 보지 않는다. decode 는 같은 입력에 같은 출력을 낸다 (무작위 금지).

Teammates subclass ``BaseWatermarkAdapter``. Two kinds of adapter are supported:
  * Full adapter (the bench embeds and decodes): implement ``metadata()``, ``embed_image()``
    and ``decode_image()``.
  * Decoder-only adapter (the teammate embeds with their own code and gives the bench a NIST
    submission folder through ``--submission_dir``): implement ``decode_image()`` only.
    ``embed_image()`` and ``metadata()`` keep their defaults, which raise NotImplementedError.
    Eval then takes the team and run metadata from ``inputs/submission.xml``.
    See ``adapters/decoder_template.py``.
``decode_batch()`` and ``decode_unwatermarked_all_lengths()`` have working defaults and are
optional GPU speedups.

Contract (checked by scripts/embed_submission.py and scripts/eval_submission.py):
  * Images are HxWx3 uint8 RGB numpy arrays.
  * ``embed_image`` returns the SAME HxW as its input.
  * ``decode_*`` must accept ANY HxW: attacks crop, pad, rotate, resize
    (160 px thumbnails up to 8000 px upscales) and change the aspect ratio.
  * ``extracted_payload`` is "" for zero-bit and a '0'/'1' string of exactly payload_length otherwise.
  * ``detection_score`` is a finite float in [0, 1] (higher = watermarked).
  * ``payload_score`` is None for zero-bit, else a finite float in [0, 1].
  * ``payload_length`` is one of 0, 64, 256 (``PAYLOAD_LENGTHS``).
  * One detection threshold (tau, 99th percentile of the run's negative scores = 1% FPR) is shared by
    all payload lengths in a run, so detection scores should mean the same thing at every length.
  * Decoding is deterministic: the same image gives the same output (no dropout, no random sampling).
  * Decoders never see ground-truth payloads.
"""
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

PAYLOAD_LENGTHS = (0, 64, 256)
# Attributes NIST's validator requires on <EmbedderRunResult>, plus teamName for the XML root.
RUN_METADATA_KEYS = ("trainingData", "priority", "trained", "desc", "link", "model")
REQUIRED_METADATA_KEYS = ("teamName",) + RUN_METADATA_KEYS

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_XML_UNSAFE = re.compile(r"[<>\"'`]")


@dataclass
class DecodeOutput:
    """Matches the 3 model-produced columns of NIST official outputs/results.csv."""
    extracted_payload: str         # "" for zero-bit; binary string of length payload_length for multi-bit
    detection_score: float         # float in [0.0, 1.0]; higher = more likely watermarked
    payload_score: Optional[float] # float in [0.0, 1.0] for multi-bit; None (empty string in CSV) for zero-bit

    def __post_init__(self) -> None:
        # Coerce numpy / 0-dim torch scalars to Python floats so the CSV writer stores plain numbers.
        # Range and NaN checks stay in eval_submission.checked_output, which names the failing setting.
        self.detection_score = float(self.detection_score)
        if self.payload_score is not None:
            self.payload_score = float(self.payload_score)


def validate_payload(payload_length: int, payload_bits: str) -> str:
    """Return payload_bits ("" for zero-bit) after checking it matches payload_length. Raises ValueError."""
    if payload_length not in PAYLOAD_LENGTHS:
        raise ValueError(f"Unsupported payload_length {payload_length!r}; expected one of {PAYLOAD_LENGTHS}")
    if payload_length == 0:
        return ""
    bits = payload_bits or ""
    if len(bits) != payload_length or set(bits) - {"0", "1"}:
        raise ValueError(f"payload_bits must be {payload_length} chars of '0'/'1', got {bits[:16]!r}... (len {len(bits)})")
    return bits


def bits_to_str(bits: Sequence[int]) -> str:
    """[0, 1, 1, ...] (any int/bool/float array) -> "011..." using bit > 0.5."""
    return "".join("1" if float(b) > 0.5 else "0" for b in np.asarray(bits).reshape(-1).tolist())


def str_to_bits(bits: str) -> np.ndarray:
    """"011..." -> np.uint8 array of 0/1."""
    if set(bits) - {"0", "1"}:
        raise ValueError("bit string may only contain '0' and '1'")
    return np.frombuffer(bits.encode("ascii"), dtype=np.uint8) - ord("0")


def clip_unit(x: float, nan_value: float = 0.0) -> float:
    """Map any float to a finite value in [0, 1] (NaN -> nan_value, +inf -> 1, -inf -> 0)."""
    x = float(x)
    if math.isnan(x):
        return float(nan_value)
    return min(1.0, max(0.0, x))


def sanitize_metadata(meta: Dict[str, object]) -> Dict[str, str]:
    """Return metadata safe for NIST submission.xml attributes.

    Checks the 7 required keys, converts values to str, drops XML-unsafe characters
    (quotes, angle brackets, backticks, control characters), maps '&' to 'and',
    collapses whitespace, normalises trained to 'T'/'F' and priority to an integer string.
    """
    missing = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
    if missing:
        raise ValueError(f"metadata() is missing keys: {missing}")
    out: Dict[str, str] = {}
    for key, value in meta.items():
        text = _CONTROL_CHARS.sub(" ", str(value)).replace("&", " and ")
        text = _XML_UNSAFE.sub("", text)
        out[str(key)] = " ".join(text.split())
    trained = out["trained"].strip().upper()
    if trained in ("TRUE", "T", "1", "YES"):
        out["trained"] = "T"
    elif trained in ("FALSE", "F", "0", "NO"):
        out["trained"] = "F"
    else:
        raise ValueError(f"metadata trained must be 'T' or 'F', got {meta['trained']!r}")
    try:
        out["priority"] = str(int(out["priority"]))
    except ValueError as exc:
        raise ValueError(f"metadata priority must be an integer, got {meta['priority']!r}") from exc
    if not out["teamName"]:
        raise ValueError("metadata teamName must be non-empty")
    return out


class BaseWatermarkAdapter(ABC):
    """Subclass this adapter to benchmark any post-hoc image watermark model on NIST_eval_v1."""

    def metadata(self) -> Dict[str, str]:
        """Return NIST EmbedderRunResult attributes:
        teamName, trainingData, priority, trained ('T'/'F'), desc, link, model.
        Tip: ``return sanitize_metadata({...})`` keeps the strings XML-safe.

        Required for embedding. Optional for eval: when this default raises, eval takes the
        metadata from the evaluated inputs/submission.xml.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement metadata(). Embedding needs it; "
            "eval reads teamName and the run attributes from inputs/submission.xml instead."
        )

    def embed_image(self, img_rgb_u8: np.ndarray, payload_length: int, payload_bits: str) -> np.ndarray:
        """Embed a watermark into an HxWx3 uint8 RGB image and return HxWx3 uint8 RGB of the SAME resolution.

        Not needed for a decoder-only adapter: the default raises NotImplementedError.

        Args:
            img_rgb_u8: Clean original image (HxWx3 uint8 RGB). Any size and aspect ratio
                (val set: 0.4-4.2 MP, portrait and landscape).
            payload_length: 0, 64, or 256.
            payload_bits: "" if payload_length == 0, else binary string of '0'/'1' of length payload_length.
                ``validate_payload(payload_length, payload_bits)`` checks it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} is a decoder-only adapter: it does not implement embed_image(). "
            "Embed with your own code into a NIST submission folder, then evaluate it with "
            "--submission_dir DIR --adapter my_decoder.py:ClassName."
        )

    @classmethod
    def can_embed(cls) -> bool:
        """True when the subclass overrides embed_image() (a full adapter, not decoder-only)."""
        return cls.embed_image is not BaseWatermarkAdapter.embed_image

    @abstractmethod
    def decode_image(self, img_rgb_u8: np.ndarray, payload_length: int) -> DecodeOutput:
        """Detect watermark presence and extract payload from an HxWx3 uint8 RGB image.

        Note: Image dimensions may differ from the original after geometric attacks (crop/pad/resize).
        """

    def decode_batch(self, imgs_rgb_u8: Sequence[np.ndarray], payload_lengths: Sequence[int]) -> List[DecodeOutput]:
        """Optional batched decode override for GPU speedup. Default loops over decode_image().

        Images in one batch can have different sizes; an override must handle that.
        """
        if len(imgs_rgb_u8) != len(payload_lengths):
            raise ValueError(f"decode_batch got {len(imgs_rgb_u8)} images but {len(payload_lengths)} payload lengths")
        return [self.decode_image(im, pl) for im, pl in zip(imgs_rgb_u8, payload_lengths)]

    def decode_unwatermarked_all_lengths(
        self, imgs_rgb_u8: Sequence[np.ndarray], lengths: Sequence[int] = (0, 64, 256)
    ) -> Dict[int, List[DecodeOutput]]:
        """Decode unwatermarked negatives under all topic payload lengths.
        Models whose backbone forward is shared across payload lengths can override this to avoid 3x GPU work.
        """
        out: Dict[int, List[DecodeOutput]] = {}
        for pl in lengths:
            out[pl] = self.decode_batch(imgs_rgb_u8, [pl] * len(imgs_rgb_u8))
        return out
