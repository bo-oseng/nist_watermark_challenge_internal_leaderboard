"""
NIST_eval_v1 공격 정의 (ATTACK_SPEC.md 와 1:1 대응, 이 파일이 기준).

- 입력/출력: HxWx3 uint8 RGB (numpy). 출력 크기는 공격에 따라 달라질 수 있음
- 모든 무작위성은 rng (numpy Generator) 로만. rng 는 (이미지 번호, 공격 ID, 단계) 로 결정되므로
  워터마크 이미지와 원본(음성), payload 3종 topic 이 같은 공격을 받는다.
- kind="np": CPU 스레드에서 실행 (numpy, OpenCV, Pillow). kind="icip": ICIP 공식 구현(torch)을 메인 스레드에서 GPU 로 실행.
- 이 파일 하나로 동작한다. ICIP 공식 공격은 주최측 attacks.py 에서 필요한 함수만 원문 그대로 옮겨 왔다 (아래 "ICIP 공식 구현").
"""

import io
import math
import zlib
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

SPEC_VERSION = "NIST_eval_v1"
SPEC_SEED = 20261211


# =====================================================================
# 기본 연산
# =====================================================================

def _pil(a):
    return Image.fromarray(a)


def _np(im):
    return np.asarray(im.convert("RGB"))


def _f(a):
    return a.astype(np.float32)


def _u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _encode(a, fmt, **kw):
    buf = io.BytesIO()
    _pil(a).save(buf, format=fmt, **kw)
    buf.seek(0)
    return _np(Image.open(buf))


def jpeg(a, q):
    return _encode(a, "JPEG", quality=int(q), subsampling=2)  # 4:2:0


def webp(a, q):
    return _encode(a, "WEBP", quality=int(q))


def avif(a, q):
    return _encode(a, "AVIF", quality=int(q))


def png(a):
    return _encode(a, "PNG")


def resize(a, s, interp=Image.BICUBIC):
    h, w = a.shape[:2]
    return _np(_pil(a).resize((max(1, round(w * s)), max(1, round(h * s))), interp))


def resize_cv(a, s, interp):
    h, w = a.shape[:2]
    return cv2.resize(a, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def resize_back(a, s, interp=cv2.INTER_LINEAR):
    """축소(또는 확대) 후 원래 크기로 복원 (antialias 없음)."""
    h, w = a.shape[:2]
    return cv2.resize(resize_cv(a, s, interp), (w, h), interpolation=interp)


def upscale(a, s, cap=8000):
    h, w = a.shape[:2]
    return resize(a, min(s, cap / max(h, w)))


def resize_max(a, side):
    h, w = a.shape[:2]
    if max(h, w) <= side:
        return a
    return resize(a, side / max(h, w))


def stretch_w(a, f):
    h, w = a.shape[:2]
    return _np(_pil(a).resize((max(1, round(w * f)), h), Image.BICUBIC))


def crop_area(a, area, rng=None, random_pos=False):
    h, w = a.shape[:2]
    k = math.sqrt(area)
    nh, nw = max(8, round(h * k)), max(8, round(w * k))
    if random_pos:
        y = int(rng.integers(0, h - nh + 1))
        x = int(rng.integers(0, w - nw + 1))
    else:
        y, x = (h - nh) // 2, (w - nw) // 2
    return np.ascontiguousarray(a[y:y + nh, x:x + nw])


def crop_aspect(a, r_land):
    """중앙 크롭으로 종횡비 맞춤. r_land: 가로형 기준 w/h (세로 이미지는 뒤집어 적용)."""
    h, w = a.shape[:2]
    r = r_land if w >= h else 1.0 / r_land
    if w / h > r:
        nw = max(8, round(h * r))
        x = (w - nw) // 2
        return np.ascontiguousarray(a[:, x:x + nw])
    nh = max(8, round(w / r))
    y = (h - nh) // 2
    return np.ascontiguousarray(a[y:y + nh])


def rotate_black(a, deg):
    return _np(_pil(a).rotate(deg, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0)))


def rotate_inscribed(a, deg):
    """회전 후 같은 종횡비의 최대 내접 사각형으로 크롭 (수평 보정 도구)."""
    h, w = a.shape[:2]
    r = _pil(a).rotate(deg, resample=Image.BICUBIC, expand=False)
    t = math.radians(abs(deg))
    s = min(w / (w * math.cos(t) + h * math.sin(t)), h / (w * math.sin(t) + h * math.cos(t)))
    nh, nw = max(8, int(h * s)), max(8, int(w * s))
    y, x = (h - nh) // 2, (w - nw) // 2
    return np.ascontiguousarray(_np(r)[y:y + nh, x:x + nw])


def pad(a, frac, color):
    h, w = a.shape[:2]
    py, px = round(h * frac), round(w * frac)
    out = np.empty((h + 2 * py, w + 2 * px, 3), np.uint8)
    out[:] = np.array(color, np.uint8)
    out[py:py + h, px:px + w] = a
    return out


def letterbox_square(a, mode):
    h, w = a.shape[:2]
    S = max(h, w)
    if mode == "blur":
        k = S / min(h, w)
        bg = _pil(a).resize((max(S, round(w * k)), max(S, round(h * k))), Image.BILINEAR)
        bw, bh = bg.size
        bg = bg.crop(((bw - S) // 2, (bh - S) // 2, (bw - S) // 2 + S, (bh - S) // 2 + S))
        small = bg.resize((max(1, S // 8), max(1, S // 8)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(4))
        out = _f(_np(small.resize((S, S), Image.BILINEAR))) * 0.8
        out = _u8(out)
    else:
        out = np.full((S, S, 3), 255 if mode == "white" else 0, np.uint8)
    y, x = (S - h) // 2, (S - w) // 2
    out[y:y + h, x:x + w] = a
    return out


def hflip(a):
    return np.ascontiguousarray(a[:, ::-1])


def perspective(a, frac, rng):
    h, w = a.shape[:2]
    d = rng.uniform(0, frac, size=(4, 2)) * np.array([w, h])
    src = np.float32([[d[0, 0], d[0, 1]], [w - 1 - d[1, 0], d[1, 1]],
                      [w - 1 - d[2, 0], h - 1 - d[2, 1]], [d[3, 0], h - 1 - d[3, 1]]])
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ---------------- 광도 ----------------

def brightness(a, f):
    return _np(ImageEnhance.Brightness(_pil(a)).enhance(f))


def contrast(a, f):
    return _np(ImageEnhance.Contrast(_pil(a)).enhance(f))


def saturation(a, f):
    return _np(ImageEnhance.Color(_pil(a)).enhance(f))


def gamma(a, g):
    lut = _u8(255.0 * (np.arange(256) / 255.0) ** g)
    return lut[a]


def hue(a, deg):
    hsv = np.array(_pil(a).convert("HSV"))
    hsv[..., 0] = ((hsv[..., 0].astype(np.int32) + round(deg / 360.0 * 256)) % 256).astype(np.uint8)
    return _np(Image.fromarray(hsv, "HSV"))


def color_temp(a, p):
    """p>0: 따뜻하게 (R 올리고 B 내림), p<0: 차갑게."""
    x = _f(a)
    x[..., 0] *= 1 + p
    x[..., 2] *= 1 - p
    return _u8(x)


def autocontrast(a, cutoff):
    return _np(ImageOps.autocontrast(_pil(a), cutoff=cutoff))


def histeq_luma(a):
    ycc = np.array(_pil(a).convert("YCbCr"))
    ycc[..., 0] = cv2.equalizeHist(np.ascontiguousarray(ycc[..., 0]))
    return _np(Image.fromarray(ycc, "YCbCr"))


def histeq_rgb(a):
    """ICIP evaluate.py _histogram_equalisation 과 동일 (채널별 equalizeHist)."""
    return np.dstack([cv2.equalizeHist(np.ascontiguousarray(a[..., c])) for c in range(3)])


# ---------------- 노이즈, 필터 ----------------

def gauss_noise(a, sigma, rng):
    return _u8(_f(a) + rng.normal(0.0, sigma, a.shape).astype(np.float32))


def gblur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigmaX=sigma, sigmaY=sigma)


def median(a, k):
    return cv2.medianBlur(a, k)


def nlm(a, h):
    bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def bilateral(a, d, sc, ss):
    return cv2.bilateralFilter(a, d, sc, ss)


def unsharp(a, amount):
    return _np(_pil(a).filter(ImageFilter.UnsharpMask(radius=2, percent=int(round(amount * 100)), threshold=0)))


def motion_blur(a, length, rng):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    ang = float(rng.uniform(0, 180))
    M = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), ang, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(a, -1, k)


# ---------------- SNS 필터 (강도 1.0 기준, 원본과 alpha 로 섞음) ----------------

def _vignette(a, strength):
    h, w = a.shape[:2]
    yy = (np.arange(h, dtype=np.float32) - (h - 1) / 2) / ((h - 1) / 2 + 1e-6)
    xx = (np.arange(w, dtype=np.float32) - (w - 1) / 2) / ((w - 1) / 2 + 1e-6)
    r2 = (yy[:, None] ** 2 + xx[None, :] ** 2) / 2.0
    return _u8(_f(a) * (1.0 - strength * r2)[..., None])


def f_warm(a, rng):
    return _vignette(contrast(color_temp(a, 0.10), 1.15), 0.25)


def f_cool(a, rng):
    return gamma(color_temp(a, -0.10), 0.9)


def f_fade(a, rng):
    return saturation(_u8(25.0 + _f(a) * (230.0 - 25.0) / 255.0), 0.7)


def f_vivid(a, rng):
    return unsharp(contrast(saturation(a, 1.4), 1.15), 0.8)


def f_bw_film(a, rng):
    g = _np(_pil(a).convert("L").convert("RGB"))
    g = contrast(g, 1.3)
    n = rng.normal(0, 6.0, g.shape[:2]).astype(np.float32)[..., None]
    return _u8(_f(g) + n)


def f_vignette(a, rng):
    return _vignette(a, 0.4)


def f_auto(a, rng):
    return unsharp(saturation(autocontrast(a, 1.0), 1.15), 0.6)


def f_skin(a, rng):
    return brightness(bilateral(a, 9, 40, 40), 1.08)


def blend(a, b, alpha):
    if alpha >= 1.0:
        return b
    return _u8((1.0 - alpha) * _f(a) + alpha * _f(b))


# ---------------- 포맷, 색공간 ----------------

def grayscale(a):
    return _np(_pil(a).convert("L").convert("RGB"))


def chroma(a, mode):
    ycc = np.array(_pil(a).convert("YCbCr"))
    h, w = ycc.shape[:2]
    for c in (1, 2):
        ch = Image.fromarray(np.ascontiguousarray(ycc[..., c]))
        small = ch.resize((max(1, w // 2), h if mode == "422" else max(1, h // 2)), Image.BILINEAR)
        if mode == "420blur":
            small = small.filter(ImageFilter.GaussianBlur(1.5))
        ycc[..., c] = np.asarray(small.resize((w, h), Image.BILINEAR))
    return _np(Image.fromarray(ycc, "YCbCr"))


_M_SRGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_M_P32XYZ = np.array([[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869], [0.0000000, 0.0451134, 1.0439444]])
_M_ADOBE2XYZ = np.array([[0.5767309, 0.1855540, 0.1881852], [0.2973769, 0.6273491, 0.0752741], [0.0270343, 0.0706872, 0.9911085]])
_M_SRGB2P3 = np.linalg.inv(_M_P32XYZ) @ _M_SRGB2XYZ
_M_SRGB2ADOBE = np.linalg.inv(_M_ADOBE2XYZ) @ _M_SRGB2XYZ


def _srgb_dec(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb_enc(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def colorspace(a, mode):
    lin = _srgb_dec(_f(a) / 255.0)
    if mode == "p3_roundtrip":
        p3 = _u8(_srgb_enc(lin @ _M_SRGB2P3.T.astype(np.float32)) * 255.0)
        back = _srgb_dec(_f(p3) / 255.0) @ np.linalg.inv(_M_SRGB2P3).T.astype(np.float32)
        return _u8(_srgb_enc(back) * 255.0)
    if mode == "p3_as_srgb":
        return _u8(_srgb_enc(lin @ _M_SRGB2P3.T.astype(np.float32)) * 255.0)
    if mode == "adobe_as_srgb":
        ad = np.clip(lin @ _M_SRGB2ADOBE.T.astype(np.float32), 0, 1) ** (1 / 2.19921875)
        return _u8(ad * 255.0)
    raise ValueError(mode)


def cmyk(a):
    return _np(_pil(a).convert("CMYK").convert("RGB"))


def palette(a, n):
    q = _pil(a).quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    return _np(q.convert("RGB"))


# =====================================================================
# ICIP 공식 구현 (torch, GPU)
# ICIP 2026 Grand Challenge 주최측 attacks.py 에서 이 평가가 쓰는 함수 11개와 보조 함수 7개를 옮겨 왔다.
#   원본: github.com/JPEG-Trust-Community/watermarking, evaluation_metric/attacks/attacks.py (MIT)
#   원본 md5 e5b231793404d98e526bea5e0c53a7a9, 옮긴 줄: _detect_layout 41-49, _to_bchw 52-74, _from_bchw 77-92, _detect_range_mode 95-110, _to_minus1_1 113-127, _from_minus1_1 130-148, _apply_attack_preserve 151-161, rotate_tensor 167-177, crop 180-206, scaled 209-228, flipping 231-242, resized 245-259, gaussian_noise 564-586, speckle_noise 589-595, blurring 598-614, brightness 617-624, sharpness 627-634, median_filtering 637-658
# 함수 본문은 한 글자도 바꾸지 않았다 (들여쓰기만 추가). torch, torchvision 은 이 공격을 처음 부를 때 import 한다.
# kornia 가 있으면 blurring, median_filtering 이 kornia 를 쓴다 (원본과 같음, 기준 결과는 kornia 0.8.2).
# =====================================================================

_ICIP = None


def _build_icip():
    import types

    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode
    try:
        import kornia  # noqa: F401
        import kornia.filters as Kf
        import kornia.enhance as Ke  # noqa: F401
        _HAS_KORNIA = True
    except Exception:
        _HAS_KORNIA = False
        print("[nist_attacks] 주의: kornia 가 없어 ICIP blurring, median_filtering 이 torch 대체 구현으로 돈다 "
              "(기준 결과와 조금 다를 수 있음). pip install kornia", flush=True)

    # ---------------- attacks.py 원문 ----------------
    def _detect_layout(x: torch.Tensor) -> str:
        # Infer tensor layout string (HW, CHW, HWC, BCHW, BHWC) from its shape
        if x.dim() == 2:
            return "HW"
        if x.dim() == 3:
            return "CHW" if x.shape[0] <= 4 else "HWC"
        if x.dim() == 4:
            return "BCHW" if x.shape[1] <= 4 else "BHWC"
        raise ValueError(f"Unsupported tensor dim={x.dim()} with shape={tuple(x.shape)}")

    def _to_bchw(x: torch.Tensor):
        # Convert an image tensor of various layouts into BCHW and return metadata to restore later
        layout = _detect_layout(x)
        meta = {
            "layout": layout,
            "dtype": x.dtype,
            "device": x.device,
        }

        if layout == "HW":
            x_bchw = x.unsqueeze(0).unsqueeze(0)               
        elif layout == "CHW":
            x_bchw = x.unsqueeze(0)                            
        elif layout == "HWC":
            x_bchw = x.permute(2, 0, 1).unsqueeze(0)          
        elif layout == "BCHW":
            x_bchw = x
        elif layout == "BHWC":
            x_bchw = x.permute(0, 3, 1, 2)                     
        else:
            raise ValueError(f"Unsupported layout={layout}")

        return x_bchw, meta

    def _from_bchw(x_bchw: torch.Tensor, meta: dict) -> torch.Tensor:
        # Restore a BCHW tensor back to the original layout recorded in meta
        layout = meta["layout"]

        if layout == "HW":
            return x_bchw[0, 0]                               
        if layout == "CHW":
            return x_bchw[0]                                   
        if layout == "HWC":
            return x_bchw[0].permute(1, 2, 0)                  
        if layout == "BCHW":
            return x_bchw
        if layout == "BHWC":
            return x_bchw.permute(0, 2, 3, 1)                  

        raise ValueError(f"Unsupported layout={layout}")

    def _detect_range_mode(x: torch.Tensor) -> str:
        # Detect value/range convention (uint8_255, float_0_1, float_0_255, float_-1_1)
        if not torch.is_floating_point(x):
            return "uint8_255"

        safe = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_min = float(safe.min().item())
        x_max = float(safe.max().item())

        if x_min >= -1.0001 and x_max <= 1.0001:
            return "float_0_1" if x_min >= -0.0001 else "float_-1_1"

        if x_min >= -0.0001 and x_max <= 255.0001:
            return "float_0_1" if x_max <= 1.0001 else "float_0_255"

        return "float_-1_1"

    def _to_minus1_1(x: torch.Tensor, mode: str) -> torch.Tensor:
        # Convert input tensor from detected mode into float range [-1, 1]
        if mode == "uint8_255":
            x01 = (x.to(torch.float32) / 255.0).clamp(0.0, 1.0)
            return (x01 * 2.0 - 1.0).clamp(-1.0, 1.0)

        if mode == "float_0_1":
            x01 = x.to(torch.float32).clamp(0.0, 1.0)
            return (x01 * 2.0 - 1.0).clamp(-1.0, 1.0)

        if mode == "float_0_255":
            x01 = (x.to(torch.float32) / 255.0).clamp(0.0, 1.0)
            return (x01 * 2.0 - 1.0).clamp(-1.0, 1.0)

        return x.to(torch.float32).clamp(-1.0, 1.0)

    def _from_minus1_1(x_m11: torch.Tensor, mode: str, orig_dtype: torch.dtype) -> torch.Tensor:
        # Convert a float [-1, 1] tensor back into the original numeric mode/dtype
        x_m11 = x_m11.clamp(-1.0, 1.0)

        if mode == "uint8_255":
            x01 = (x_m11 + 1.0) / 2.0
            x255 = (x01 * 255.0).round().clamp(0.0, 255.0)
            return x255.to(torch.uint8)

        if mode == "float_0_1":
            x01 = (x_m11 + 1.0) / 2.0
            return x01.clamp(0.0, 1.0).to(orig_dtype)

        if mode == "float_0_255":
            x01 = (x_m11 + 1.0) / 2.0
            x255 = (x01 * 255.0).clamp(0.0, 255.0)
            return x255.to(orig_dtype)

        return x_m11.to(orig_dtype)

    def _apply_attack_preserve(x: torch.Tensor, attack_fn, *args, **kwargs) -> torch.Tensor:
        # Run an attack in a normalized BCHW, [-1,1] space and then restore original layout/range
        x_bchw, meta = _to_bchw(x)
        range_mode = _detect_range_mode(x_bchw)

        x_m11 = _to_minus1_1(x_bchw, range_mode).to(meta["device"])
        y_m11 = attack_fn(x_m11, *args, **kwargs).clamp(-1.0, 1.0)

        y_bchw = _from_minus1_1(y_m11, range_mode, meta["dtype"]).to(meta["device"])
        y = _from_bchw(y_bchw, meta)
        return y

    def rotate_tensor(x: torch.Tensor, angle: float) -> torch.Tensor:
        # Rotate an image tensor by angle degrees
        def _core(z: torch.Tensor):
            return TF.rotate(
                z,
                angle=float(angle),
                interpolation=InterpolationMode.BILINEAR,
                expand=False,
                fill=-1.0,
            )
        return _apply_attack_preserve(x, _core)

    def crop(x: torch.Tensor, pct: float) -> torch.Tensor:
        # Center-crop by a percentage of the image size, then resize back to original resolution
        def _core(z: torch.Tensor):
            _, _, H, W = z.shape

            dy = int(round(H * (float(pct) / 100.0)))
            dx = int(round(W * (float(pct) / 100.0)))

            dy = max(0, min(dy, (H - 2) // 2))
            dx = max(0, min(dx, (W - 2) // 2))

            if dy == 0 and dx == 0:
                return z

            new_h = H - 2 * dy
            new_w = W - 2 * dx

            cropped = TF.crop(z, top=dy, left=dx, height=new_h, width=new_w)
            resized = TF.resize(
                cropped,
                size=[H, W],
                interpolation=InterpolationMode.BILINEAR,
                antialias=False,
            )
            return resized

        return _apply_attack_preserve(x, _core)

    def scaled(x: torch.Tensor, scale: float) -> torch.Tensor:
        # Resize image by a scale factor (or percentage if >3), then resize back to original size
        def _core(z: torch.Tensor):
            _, _, H, W = z.shape
            s = float(scale)

            if s > 3.0:
                s = 1.0 + (s / 100.0)

            if s <= 0:
                return z

            new_h = max(1, int(round(H * s)))
            new_w = max(1, int(round(W * s)))

            bigger = TF.resize(z, [new_h, new_w], interpolation=InterpolationMode.BILINEAR, antialias=False)
            back   = TF.resize(bigger, [H, W], interpolation=InterpolationMode.BILINEAR, antialias=False)
            return back

        return _apply_attack_preserve(x, _core)

    def flipping(x: torch.Tensor, mode: str) -> torch.Tensor:
        # Flip the image horizontally (H), vertically (V), both (B)
        def _core(z: torch.Tensor):
            m = str(mode).upper()
            if m == "H":
                return torch.flip(z, dims=[3])
            if m == "V":
                return torch.flip(z, dims=[2])
            if m == "B":
                return torch.flip(z, dims=[2, 3])
            return z
        return _apply_attack_preserve(x, _core)

    def resized(x: torch.Tensor, pct: int) -> torch.Tensor:
        # Downsample by a percentage amount, then upsample back to original size
        def _core(z: torch.Tensor):
            _, _, H, W = z.shape
            level_ratio = int(pct) / 100.0
            down = max(0.2, 1.0 - level_ratio)

            new_h = max(1, int(round(H * down)))
            new_w = max(1, int(round(W * down)))

            small = TF.resize(z, size=[new_h, new_w], interpolation=InterpolationMode.BILINEAR, antialias=False)
            back  = TF.resize(small, size=[H, W], interpolation=InterpolationMode.BILINEAR, antialias=False)
            return back

        return _apply_attack_preserve(x, _core)

    def gaussian_noise(x: torch.Tensor, var: float = 0.01) -> torch.Tensor:
        # Add zero-mean Gaussian noise (variance in 0–1 scale)
        def _core(z: torch.Tensor):
            z = z.clamp(-1.0, 1.0)
            v = float(var)

            if v > 1.0:
                sigma01 = v / 255.0
                v = sigma01 * sigma01

            sigma01 = math.sqrt(max(v, 0.0))
            sigma_m11 = 2.0 * sigma01  

            noise = torch.normal(
                mean=0.0,
                std=sigma_m11,
                size=z.shape,
                device=z.device,
                dtype=z.dtype,
            )
            return (z + noise).clamp(-1.0, 1.0)

        return _apply_attack_preserve(x, _core)

    def speckle_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
        # Add multiplicative (speckle) noise
        def _core(z: torch.Tensor):
            z = z.clamp(-1.0, 1.0)
            noise = torch.randn_like(z) * float(sigma)
            return (z + z * noise).clamp(-1.0, 1.0)
        return _apply_attack_preserve(x, _core)

    def blurring(x: torch.Tensor, k: int) -> torch.Tensor:
        # Apply Gaussian blur with kernel size k
        def _core(z: torch.Tensor):
            kk = int(k)
            if kk % 2 == 0:
                kk += 1

            if _HAS_KORNIA:
                sigma = float(kk) / 6.0
                out = Kf.gaussian_blur2d(z, (kk, kk), (sigma, sigma))
                return out.clamp(-1.0, 1.0)

            sigma = float(kk) / 6.0
            out = TF.gaussian_blur(z, kernel_size=[kk, kk], sigma=[sigma, sigma])
            return out.clamp(-1.0, 1.0)

        return _apply_attack_preserve(x, _core)

    def brightness(x: torch.Tensor, factor: float) -> torch.Tensor:
        # Scale image brightness by multiplying values in [0,1] space, then convert back
        def _core(z: torch.Tensor) -> torch.Tensor:
            z = z.clamp(-1.0, 1.0)
            z01 = (z + 1.0) / 2.0
            out01 = (z01 * float(factor)).clamp(0.0, 1.0)
            return (out01 * 2.0 - 1.0).clamp(-1.0, 1.0)
        return _apply_attack_preserve(x, _core)

    def sharpness(x: torch.Tensor, amount: float = 1.0) -> torch.Tensor:
        # Apply simple unsharp masking: add back (original - blurred) scaled by amount
        def _core(z: torch.Tensor) -> torch.Tensor:
            z = z.clamp(-1.0, 1.0)
            blur = F.avg_pool2d(z, kernel_size=3, stride=1, padding=1)
            out = z + float(amount) * (z - blur)
            return out.clamp(-1.0, 1.0)
        return _apply_attack_preserve(x, _core)

    def median_filtering(x: torch.Tensor, k: int) -> torch.Tensor:
        # Apply median filtering with kernel size k
        def _core(z: torch.Tensor):
            kk = int(k)
            if kk % 2 == 0:
                kk += 1

            z = z.clamp(-1.0, 1.0)

            if _HAS_KORNIA:
                out = Kf.median_blur(z, (kk, kk))
                return out.clamp(-1.0, 1.0)

            B, C, H, W = z.shape
            pad = kk // 2
            z_pad = F.pad(z, (pad, pad, pad, pad), mode="reflect")
            patches = z_pad.unfold(2, kk, 1).unfold(3, kk, 1)
            patches = patches.contiguous().view(B, C, H, W, kk * kk)
            median_vals = patches.median(dim=-1).values
            return median_vals.clamp(-1.0, 1.0)

        return _apply_attack_preserve(x, _core)
    # ---------------- 원문 끝 ----------------

    return types.SimpleNamespace(rotate_tensor=rotate_tensor, crop=crop, scaled=scaled, flipping=flipping, resized=resized, gaussian_noise=gaussian_noise, speckle_noise=speckle_noise, blurring=blurring, brightness=brightness, sharpness=sharpness, median_filtering=median_filtering, HAS_KORNIA=_HAS_KORNIA)


def _icip_mod():
    global _ICIP
    if _ICIP is None:
        _ICIP = _build_icip()
    return _ICIP


def icip_call(name, *args):
    def run(a, rng, dev):
        import torch
        A = _icip_mod()
        x = torch.from_numpy(np.ascontiguousarray(a)).to(dev).permute(2, 0, 1)[None].float().div(255.0)
        torch.manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
        with torch.no_grad():
            y = getattr(A, name)(x, *args)
        return (y[0].clamp(0, 1).permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
    return run


# =====================================================================
# 공격 목록
# =====================================================================

@dataclass
class Setting:
    cat: str            # A~H
    aid: str            # 공격 ID (예: A1)
    name: str           # 공격 이름
    level: str          # L1/L2/L3/ICIP/S/X/none
    desc: str           # 이 단계의 파라미터 설명
    fn: Callable        # np: fn(a, rng) / icip: fn(a, rng, dev)
    kind: str = "np"
    group: str = field(default="main")  # main | diag | ext | clean

    @property
    def key(self):
        return f"{self.aid}_{self.level}" if self.level not in ("none",) else "none"

    def rng(self, img_idx):
        h = zlib.crc32(self.key.encode())
        return np.random.default_rng([SPEC_SEED, int(img_idx), h])


CATEGORIES = {
    "A": "압축, 재인코딩",
    "B": "리사이즈, 리샘플링",
    "C": "기하",
    "D": "광도",
    "E": "노이즈, 필터",
    "F": "SNS 필터",
    "G": "포맷, 파이프라인 효과",
    "H": "다단계 파이프라인",
}

S = []


def add(cat, aid, name, levels, kind="np"):
    """levels: [(level, desc, fn)]"""
    for lv, desc, fn in levels:
        grp = {"S": "diag", "X": "ext"}.get(lv, "main")
        S.append(Setting(cat, aid, name, lv, desc, fn, kind, grp))


def pm(rng, a, b):
    """± 항목: 이미지마다 한쪽 선택."""
    return a if rng.integers(0, 2) == 0 else b


# ---- 기준 (변환 없음) ----
S.append(Setting("-", "none", "변환 없음", "none", "-", lambda a, r: a, "np", "clean"))

# ---- A. 압축 ----
add("A", "A1", "JPEG", [(lv, f"q{q}", (lambda a, r, q=q: jpeg(a, q))) for lv, q in (("L1", 90), ("L2", 70), ("L3", 50), ("S", 30))]
    + [("S", "q15", lambda a, r: jpeg(a, 15))])
add("A", "A2", "WebP", [(lv, f"q{q}", (lambda a, r, q=q: webp(a, q))) for lv, q in (("L1", 90), ("L2", 70), ("L3", 50), ("S", 30))]
    + [("S", "q10", lambda a, r: webp(a, 10))])
add("A", "A3", "AVIF (확장)", [("X", f"q{q}", (lambda a, r, q=q: avif(a, q))) for q in (85, 65, 45)])

# ---- B. 리사이즈 ----
add("B", "B1", "축소 (bicubic)", [(lv, f"x{s}", (lambda a, r, s=s: resize(a, s))) for lv, s in (("L1", 0.75), ("L2", 0.5), ("L3", 0.3), ("S", 0.15))])
add("B", "B2", "확대 (bicubic)", [(lv, f"x{s}", (lambda a, r, s=s: upscale(a, s))) for lv, s in (("L1", 1.25), ("L2", 1.5), ("L3", 2.0))])
add("B", "B3", "보간 방식 변경", [
    ("L1", "Lanczos x0.75", lambda a, r: resize(a, 0.75, Image.LANCZOS)),
    ("L2", "bilinear(antialias 없음) x0.5", lambda a, r: resize_cv(a, 0.5, cv2.INTER_LINEAR)),
    ("L3", "nearest x0.5", lambda a, r: resize_cv(a, 0.5, cv2.INTER_NEAREST)),
])
add("B", "B4", "긴 변 고정 리사이즈", [(lv, f"{s}px", (lambda a, r, s=s: resize_max(a, s))) for lv, s in (("L1", 2048), ("L2", 1080), ("L3", 512))])
add("B", "B5", "종횡비 변경 (가로만)", [(lv, f"가로 x{f}", (lambda a, r, f=f: stretch_w(a, f))) for lv, f in (("L1", 0.9), ("L2", 0.75), ("L3", 0.6))])
add("B", "B6", "ICIP Resizing", [("ICIP", "pct 30 (0.7배 후 복원)", icip_call("resized", 30))], kind="icip")
add("B", "B7", "ICIP Scaling", [("ICIP", "scale 0.5 (후 복원)", icip_call("scaled", 0.5))], kind="icip")

# ---- C. 기하 (크롭은 L1 없음, L2 80%, L3 70%) ----
add("C", "C1", "중앙 크롭", [(lv, f"면적 {int(ar * 100)}%", (lambda a, r, ar=ar: crop_area(a, ar))) for lv, ar in (("L2", 0.8), ("L3", 0.7), ("S", 0.6), ("S", 0.4))])
add("C", "C2", "무작위 위치 크롭", [(lv, f"면적 {int(ar * 100)}%", (lambda a, r, ar=ar: crop_area(a, ar, r, True))) for lv, ar in (("L2", 0.8), ("L3", 0.7), ("S", 0.6), ("S", 0.4))])
add("C", "C3", "SNS 비율 크롭", [("L2", "4:3 (세로 3:4)", lambda a, r: crop_aspect(a, 4 / 3)), ("L3", "1:1", lambda a, r: crop_aspect(a, 1.0))])
add("C", "C4", "회전, 검정 모서리", [(lv, f"±{d}°", (lambda a, r, d=d: rotate_black(a, pm(r, d, -d)))) for lv, d in (("L1", 2), ("L2", 5), ("L3", 10), ("S", 20))])
add("C", "C5", "회전 후 내접 크롭", [(lv, f"±{d}°", (lambda a, r, d=d: rotate_inscribed(a, pm(r, d, -d)))) for lv, d in (("L1", 2), ("L2", 4), ("L3", 6))])
add("C", "C6", "단색 패딩", [
    ("L1", "5% 흰색", lambda a, r: pad(a, 0.05, (255, 255, 255))),
    ("L2", "10% 검정", lambda a, r: pad(a, 0.10, (0, 0, 0))),
    ("L3", "20% 검정", lambda a, r: pad(a, 0.20, (0, 0, 0))),
    ("S", "30% 검정", lambda a, r: pad(a, 0.30, (0, 0, 0))),
])
add("C", "C7", "정사각형 레터박스", [("L1", "흰색", lambda a, r: letterbox_square(a, "white")),
                                ("L2", "검정", lambda a, r: letterbox_square(a, "black")),
                                ("L3", "흐린 배경", lambda a, r: letterbox_square(a, "blur"))])
add("C", "C9", "원근 변형 (확장)", [("X", f"{int(f * 100)}%", (lambda a, r, f=f: perspective(a, f, r))) for f in (0.02, 0.04, 0.07)])
add("C", "C10", "ICIP Rotation", [("ICIP", "15°", icip_call("rotate_tensor", 15))], kind="icip")
add("C", "C11", "ICIP Cropping", [("ICIP", "각 변 10% (면적 64%) 후 복원", icip_call("crop", 10))], kind="icip")
add("C", "C12", "ICIP Flipping", [("ICIP", "좌우", icip_call("flipping", "H"))], kind="icip")

# ---- D. 광도 ----
add("D", "D1", "밝기", [(lv, f"x{u}/x{d}", (lambda a, r, u=u, d=d: brightness(a, pm(r, u, d)))) for lv, u, d in (("L1", 1.15, 0.85), ("L2", 1.3, 0.7), ("L3", 1.6, 0.5))])
add("D", "D2", "대비", [(lv, f"x{u}/x{d}", (lambda a, r, u=u, d=d: contrast(a, pm(r, u, d)))) for lv, u, d in (("L1", 1.15, 0.85), ("L2", 1.3, 0.7), ("L3", 1.6, 0.5))])
add("D", "D3", "감마", [(lv, f"{u}/{d}", (lambda a, r, u=u, d=d: gamma(a, pm(r, u, d)))) for lv, u, d in (("L1", 0.9, 1.1), ("L2", 0.75, 1.35), ("L3", 0.55, 1.8))])
add("D", "D4", "색상 회전", [(lv, f"±{d}°", (lambda a, r, d=d: hue(a, pm(r, d, -d)))) for lv, d in (("L1", 5), ("L2", 15), ("L3", 30))])
add("D", "D5", "채도", [(lv, f"x{u}/x{d}", (lambda a, r, u=u, d=d: saturation(a, pm(r, u, d)))) for lv, u, d in (("L1", 1.2, 0.8), ("L2", 1.5, 0.5), ("L3", 2.0, 0.2))])
add("D", "D6", "색온도", [(lv, f"±{int(p * 100)}%", (lambda a, r, p=p: color_temp(a, pm(r, p, -p)))) for lv, p in (("L1", 0.05), ("L2", 0.10), ("L3", 0.20))])
add("D", "D7", "자동 레벨", [(lv, f"cutoff {c}%", (lambda a, r, c=c: autocontrast(a, c))) for lv, c in (("L1", 0.5), ("L2", 2), ("L3", 5))])
add("D", "D8", "히스토그램 평활화 (밝기 채널)", [("L3", "Y 채널 equalizeHist", lambda a, r: histeq_luma(a))])
add("D", "D9", "ICIP Brightness", [("ICIP", "x1.3", icip_call("brightness", 1.3))], kind="icip")
add("D", "D10", "ICIP Gamma", [("ICIP", "x^1.5", lambda a, r: gamma(a, 1.5))])  # ICIP evaluate.py 와 같은 연산
add("D", "D11", "ICIP Histogram eq.", [("ICIP", "RGB 채널별", lambda a, r: histeq_rgb(a))])

# ---- E. 노이즈, 필터 ----
add("E", "E1", "가우시안 노이즈", [(lv, f"σ{s}", (lambda a, r, s=s: gauss_noise(a, s, r))) for lv, s in (("L1", 3), ("L2", 8), ("L3", 15), ("S", 25))])
add("E", "E2", "가우시안 블러", [(lv, f"σ{s}px", (lambda a, r, s=s: gblur(a, s))) for lv, s in (("L1", 0.5), ("L2", 1.0), ("L3", 2.0), ("S", 3.0))])
add("E", "E3", "median", [(lv, f"k{k}", (lambda a, r, k=k: median(a, k))) for lv, k in (("L1", 3), ("L2", 5), ("L3", 7))])
add("E", "E4", "노이즈 제거 NLM", [(lv, f"h{h}", (lambda a, r, h=h: nlm(a, h))) for lv, h in (("L1", 3), ("L2", 7), ("L3", 12))])
add("E", "E5", "bilateral", [(lv, f"d{d} σ{s}", (lambda a, r, d=d, s=s: bilateral(a, d, s, s))) for lv, d, s in (("L1", 5, 25), ("L2", 9, 50), ("L3", 9, 100))])
add("E", "E6", "샤픈 (unsharp)", [(lv, f"amount {m}", (lambda a, r, m=m: unsharp(a, m))) for lv, m in (("L1", 0.5), ("L2", 1.0), ("L3", 2.0))])
add("E", "E7", "노이즈 → 노이즈 제거", [(lv, f"σ{s} → NLM h{h}", (lambda a, r, s=s, h=h: nlm(gauss_noise(a, s, r), h))) for lv, s, h in (("L1", 5, 5), ("L2", 10, 10), ("L3", 20, 15))])
add("E", "E8", "모션 블러 (확장)", [("X", f"{n}px", (lambda a, r, n=n: motion_blur(a, n, r))) for n in (5, 9, 15)])
add("E", "E9", "ICIP Gaussian noise", [("ICIP", "var 0.01", icip_call("gaussian_noise", 0.01))], kind="icip")
add("E", "E10", "ICIP Speckle noise", [("ICIP", "σ0.3", icip_call("speckle_noise", 0.3))], kind="icip")
add("E", "E11", "ICIP Blurring", [("ICIP", "k5", icip_call("blurring", 5))], kind="icip")
add("E", "E12", "ICIP Sharpness", [("ICIP", "amount 1.25", icip_call("sharpness", 1.25))], kind="icip")
add("E", "E13", "ICIP Median", [("ICIP", "k5", icip_call("median_filtering", 5))], kind="icip")

# ---- F. SNS 필터 (alpha L1 0.4, L2 0.7, L3 1.0) ----
for aid, name, fn in (("F1", "warm", f_warm), ("F2", "cool", f_cool), ("F3", "fade", f_fade), ("F4", "vivid", f_vivid),
                      ("F5", "흑백 필름", f_bw_film), ("F6", "비네팅", f_vignette), ("F7", "자동 보정", f_auto), ("F8", "피부 보정", f_skin)):
    add("F", aid, name, [(lv, f"α{al}", (lambda a, r, fn=fn, al=al: blend(a, fn(a, r), al))) for lv, al in (("L1", 0.4), ("L2", 0.7), ("L3", 1.0))])

# ---- G. 포맷 ----
add("G", "G1", "흑백 변환", [("L2", "L → RGB", lambda a, r: grayscale(a))])
add("G", "G2", "크로마 서브샘플링", [("L1", "4:2:2", lambda a, r: chroma(a, "422")), ("L2", "4:2:0", lambda a, r: chroma(a, "420")),
                               ("L3", "4:2:0 + 크로마 블러", lambda a, r: chroma(a, "420blur"))])
add("G", "G3", "색공간 변환", [("L1", "sRGB→P3→sRGB 왕복", lambda a, r: colorspace(a, "p3_roundtrip")),
                          ("L2", "P3 값을 sRGB 로 해석", lambda a, r: colorspace(a, "p3_as_srgb")),
                          ("L3", "Adobe RGB 값을 sRGB 로 해석", lambda a, r: colorspace(a, "adobe_as_srgb"))])
# G4 CMYK 왕복은 제외: Pillow 의 RGB→CMYK→RGB 는 손실 없이 되돌아가 변환이 되지 않음 (ICC 프로파일 없이는 의미 없음)
add("G", "G5", "색 수 감소 (팔레트)", [(lv, f"{n}색", (lambda a, r, n=n: palette(a, n))) for lv, n in (("L1", 256), ("L2", 128), ("L3", 64))])
add("G", "G6", "재저장 체인", [
    ("L1", "JPEG95→WebP85→JPEG90", lambda a, r: jpeg(webp(jpeg(a, 95), 85), 90)),
    ("L2", "JPEG85 x3", lambda a, r: jpeg(jpeg(jpeg(a, 85), 85), 85)),
    ("L3", "JPEG75 x5 → WebP70", lambda a, r: webp(jpeg(jpeg(jpeg(jpeg(jpeg(a, 75), 75), 75), 75), 75), 70)),
])
add("G", "G7", "무손실 재저장 (PNG)", [("L1", "PNG", lambda a, r: png(a))])

# ---- H. 다단계 ----
add("H", "H1", "축소 → 압축 → 크롭", [
    ("L1", "x0.75 → JPEG85 → 면적 90%", lambda a, r: crop_area(jpeg(resize(a, 0.75), 85), 0.9)),
    ("L2", "x0.5 → JPEG70 → 80%", lambda a, r: crop_area(jpeg(resize(a, 0.5), 70), 0.8)),
    ("L3", "x0.35 → JPEG50 → 70%", lambda a, r: crop_area(jpeg(resize(a, 0.35), 50), 0.7)),
])
add("H", "H2", "SNS 업로드", [
    ("L1", "1080 → JPEG85", lambda a, r: jpeg(resize_max(a, 1080), 85)),
    ("L2", "warm α0.7 → 1080 → JPEG75", lambda a, r: jpeg(resize_max(blend(a, f_warm(a, r), 0.7), 1080), 75)),
    ("L3", "1:1 → warm → 1080 → JPEG70 → 720 → WebP60",
     lambda a, r: webp(resize_max(jpeg(resize_max(f_warm(crop_aspect(a, 1.0), r), 1080), 70), 720), 60)),
])
add("H", "H3", "메신저 전달", [
    ("L1", "1600 → JPEG80", lambda a, r: jpeg(resize_max(a, 1600), 80)),
    ("L2", "(1280 → JPEG70) x2", lambda a, r: jpeg(resize_max(jpeg(resize_max(a, 1280), 70), 1280), 70)),
    ("L3", "(960 → JPEG60) x3", lambda a, r: jpeg(resize_max(jpeg(resize_max(jpeg(resize_max(a, 960), 60), 960), 60), 960), 60)),
])
add("H", "H4", "사진 편집", [
    ("L1", "±2° 내접 크롭 → 밝기 x1.1 → JPEG90", lambda a, r: jpeg(brightness(rotate_inscribed(a, pm(r, 2, -2)), 1.1), 90)),
    ("L2", "±4° → 대비 x1.2, 채도 x1.2 → JPEG80", lambda a, r: jpeg(saturation(contrast(rotate_inscribed(a, pm(r, 4, -4)), 1.2), 1.2), 80)),
    ("L3", "±6° → 감마 0.8 → warm → 샤픈 → JPEG70", lambda a, r: jpeg(unsharp(f_warm(gamma(rotate_inscribed(a, pm(r, 6, -6)), 0.8), r), 1.0), 70)),
])
add("H", "H5", "화면 표시, 스크린샷", [
    ("L1", "x0.75 → PNG", lambda a, r: resize(a, 0.75)),
    ("L2", "x0.5 → 흰 테두리 5% → PNG", lambda a, r: pad(resize(a, 0.5), 0.05, (255, 255, 255))),
    ("L3", "x0.5 → 테두리 → 4:2:0 → JPEG75", lambda a, r: jpeg(chroma(pad(resize(a, 0.5), 0.05, (255, 255, 255)), "420"), 75)),
])
add("H", "H6", "노이즈 제거 앱", [
    ("L1", "σ5 → NLM h5 → JPEG90", lambda a, r: jpeg(nlm(gauss_noise(a, 5, r), 5), 90)),
    ("L2", "σ10 → h10 → 샤픈 1.0 → JPEG80", lambda a, r: jpeg(unsharp(nlm(gauss_noise(a, 10, r), 10), 1.0), 80)),
    ("L3", "σ20 → h15 → 샤픈 1.0 → JPEG70", lambda a, r: jpeg(unsharp(nlm(gauss_noise(a, 20, r), 15), 1.0), 70)),
])
add("H", "H7", "썸네일", [(lv, f"{s}px → JPEG{q}", (lambda a, r, s=s, q=q: jpeg(resize_max(a, s), q))) for lv, s, q in (("L1", 512, 80), ("L2", 256, 75), ("L3", 160, 70))])
add("H", "H8", "회전 → 크롭 → WebP", [
    ("L1", "±2° → 면적 90% → WebP75", lambda a, r: webp(crop_area(rotate_black(a, pm(r, 2, -2)), 0.9), 75)),
    ("L2", "±5° → 80% → WebP60", lambda a, r: webp(crop_area(rotate_black(a, pm(r, 5, -5)), 0.8), 60)),
    ("L3", "±10° → 70% → WebP50", lambda a, r: webp(crop_area(rotate_black(a, pm(r, 10, -10)), 0.7), 50)),
])

# 같은 (공격, 단계) 가 S 에 여러 개면 키가 겹치므로 desc 로 구분
_seen = {}
for s in S:
    k = s.key
    if k in _seen:
        _seen[k] += 1
        s.level = f"{s.level}{_seen[k]}"
    else:
        _seen[k] = 1

SETTINGS = S
assert len({s.key for s in SETTINGS}) == len(SETTINGS)


def get_settings(groups=("clean", "main", "diag", "ext"), levels=None):
    out = [s for s in SETTINGS if s.group in groups]
    if levels is not None:
        out = [s for s in out if s.level in levels or s.group == "clean"]
    return out


if __name__ == "__main__":
    from collections import Counter
    c = Counter(s.group for s in SETTINGS)
    print(f"{SPEC_VERSION}: 설정 {len(SETTINGS)}개 {dict(c)}")
    for s in SETTINGS:
        print(f"{s.group:5s} {s.cat} {s.key:10s} {s.name:24s} {s.desc}")
