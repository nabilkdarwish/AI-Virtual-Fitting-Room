"""
model_preprocessing.py - Input validation, aspect-preserving letterboxing, mask dilation,
and original-size restoration for `03_AI_Models`.

Named `model_preprocessing.py` (instead of `preprocessing.py`) so it never collides in
`sys.modules` with `02_Image_Processing/preprocessing.py` during full-system integration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

__all__ = [
    "TryOnInputError",
    "prepare_inputs",
    "prepare_inputs_with_meta",
    "restore_to_orig_size",
]


class TryOnInputError(ValueError):
    """Raised when person, garment, or clothing mask inputs violate the VTON contract."""


def _resample_lanczos() -> Any:
    return getattr(Image, "Resampling", Image).LANCZOS


def _resample_nearest() -> Any:
    return getattr(Image, "Resampling", Image).NEAREST


def _to_rgb_pil(source: Any, field_name: str) -> Image.Image:
    if source is None:
        raise TryOnInputError(f"'{field_name}' must not be None.")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise TryOnInputError(f"'{field_name}' file not found: {path}")
        try:
            with Image.open(path) as raw:
                return ImageOps.exif_transpose(raw).convert("RGB")
        except Exception as exc:
            raise TryOnInputError(f"Failed to open '{field_name}' image: {exc}") from exc

    if isinstance(source, Image.Image):
        if source.width <= 0 or source.height <= 0:
            raise TryOnInputError(f"'{field_name}' has empty dimensions: {source.size}.")
        return ImageOps.exif_transpose(source).convert("RGB")

    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise TryOnInputError(f"'{field_name}' numpy array is empty.")
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise TryOnInputError(
                f"'{field_name}' expected shape (H, W, 3) or (H, W, 4), got {arr.shape}."
            )
        if np.issubdtype(arr.dtype, np.floating):
            if float(np.nanmax(arr)) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr[:, :, :3], mode="RGB")

    raise TryOnInputError(
        f"Unsupported type for '{field_name}': {type(source).__name__}. "
        "Expected PIL.Image, numpy.ndarray, or file path."
    )


def _to_binary_mask_pil(source: Any) -> Image.Image:
    if source is None:
        raise TryOnInputError("'clothing_mask' must not be None.")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise TryOnInputError(f"'clothing_mask' file not found: {path}")
        try:
            with Image.open(path) as raw:
                arr = np.asarray(ImageOps.exif_transpose(raw).convert("L"))
        except Exception as exc:
            raise TryOnInputError(f"Failed to open 'clothing_mask': {exc}") from exc
    elif isinstance(source, Image.Image):
        if source.width <= 0 or source.height <= 0:
            raise TryOnInputError(f"'clothing_mask' has empty dimensions: {source.size}.")
        arr = np.asarray(ImageOps.exif_transpose(source).convert("L"))
    elif isinstance(source, np.ndarray):
        if source.size == 0:
            raise TryOnInputError("'clothing_mask' numpy array is empty.")
        if source.ndim == 3 and source.shape[2] == 1:
            arr = source[:, :, 0]
        elif source.ndim == 3 and source.shape[2] in (3, 4):
            arr = source[:, :, 0]
        elif source.ndim == 2:
            arr = source
        else:
            raise TryOnInputError(
                f"'clothing_mask' expected 2D mask (H, W), got shape {source.shape}."
            )
    else:
        raise TryOnInputError(
            f"Unsupported type for 'clothing_mask': {type(source).__name__}."
        )

    if arr.dtype == np.bool_:
        binary = np.where(arr, 255, 0).astype(np.uint8)
    else:
        arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0)
        max_val = float(arr_f.max()) if arr_f.size else 0.0
        thresh = 0.5 if max_val <= 1.0 else 127.5
        binary = np.where(arr_f >= thresh, 255, 0).astype(np.uint8)

    return Image.fromarray(binary, mode="L")


def _letterbox(
    img: Image.Image,
    target_size: tuple[int, int],
    *,
    fill: int | tuple[int, int, int],
    is_mask: bool = False,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    target_w, target_h = int(target_size[0]), int(target_size[1])
    src_w, src_h = img.size
    scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
    new_w = max(1, min(target_w, int(round(src_w * scale))))
    new_h = max(1, min(target_h, int(round(src_h * scale))))

    resized = img.resize(
        (new_w, new_h),
        resample=_resample_nearest() if is_mask else _resample_lanczos(),
    )
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2

    canvas = Image.new(img.mode, (target_w, target_h), color=fill)
    canvas.paste(resized, (pad_left, pad_top))
    content_box = (pad_left, pad_top, pad_left + new_w, pad_top + new_h)
    return canvas, content_box


def _dilate_binary_mask(mask_pil: Image.Image, dilate_px: int) -> Image.Image:
    if dilate_px <= 0:
        return mask_pil
    k = 2 * int(dilate_px) + 1
    try:
        import cv2

        arr = np.asarray(mask_pil, dtype=np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(arr, kernel, iterations=1)
        binary = np.where(dilated >= 128, 255, 0).astype(np.uint8)
        return Image.fromarray(binary, mode="L")
    except ImportError:
        # PIL MaxFilter supports odd kernels >= 3
        pil_k = max(3, k | 1)
        out = mask_pil.filter(ImageFilter.MaxFilter(size=pil_k))
        arr = np.asarray(out, dtype=np.uint8)
        binary = np.where(arr >= 128, 255, 0).astype(np.uint8)
        return Image.fromarray(binary, mode="L")


def prepare_inputs_with_meta(
    person_image: Any,
    garment_image: Any,
    clothing_mask: Any,
    size: tuple[int, int] = (768, 1024),
    dilate_px: int = 8,
) -> tuple[Image.Image, Image.Image, Image.Image, dict[str, Any]]:
    """
    Validate and letterbox `(person_image, garment_image, clothing_mask)` to `size = (W, H)`.

    Returns `(person_pil, garment_pil, mask_pil, meta)` where `meta` stores
    `orig_size` and `content_box` for exact `restore_to_orig_size(...)` inversion.
    """
    if len(size) != 2 or int(size[0]) <= 0 or int(size[1]) <= 0:
        raise TryOnInputError(f"Invalid target size: {size}. Expected positive (width, height).")
    if int(dilate_px) < 0:
        raise TryOnInputError(f"dilate_px must be >= 0, got {dilate_px}.")

    person_pil = _to_rgb_pil(person_image, "person_image")
    garment_pil = _to_rgb_pil(garment_image, "garment_image")
    mask_pil = _to_binary_mask_pil(clothing_mask)

    if mask_pil.size != person_pil.size:
        raise TryOnInputError(
            f"clothing_mask size {mask_pil.size} does not match person_image size {person_pil.size}."
        )

    target_size = (int(size[0]), int(size[1]))
    person_out, content_box = _letterbox(person_pil, target_size, fill=(0, 0, 0), is_mask=False)
    mask_out, _ = _letterbox(mask_pil, target_size, fill=0, is_mask=True)
    garment_out, _ = _letterbox(garment_pil, target_size, fill=(255, 255, 255), is_mask=False)

    mask_out = _dilate_binary_mask(mask_out, int(dilate_px))

    meta: dict[str, Any] = {
        "orig_size": person_pil.size,  # (orig_w, orig_h)
        "content_box": content_box,  # (left, top, right, bottom)
        "target_size": target_size,
    }
    return person_out, garment_out, mask_out, meta


def prepare_inputs(
    person_image: Any,
    garment_image: Any,
    clothing_mask: Any,
    size: tuple[int, int] = (768, 1024),
    dilate_px: int = 8,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Validate and prepare `(person_pil, garment_pil, mask_pil)` at target `size`."""
    person_out, garment_out, mask_out, _ = prepare_inputs_with_meta(
        person_image, garment_image, clothing_mask, size=size, dilate_px=dilate_px
    )
    return person_out, garment_out, mask_out


def restore_to_orig_size(
    image: Image.Image,
    orig_size: tuple[int, int],
    content_box: tuple[int, int, int, int],
) -> Image.Image:
    """Unletterbox `image` using `content_box` and resize back to `orig_size = (W, H)`."""
    w, h = image.size
    left = max(0, min(w - 1, int(content_box[0])))
    top = max(0, min(h - 1, int(content_box[1])))
    right = max(left + 1, min(w, int(content_box[2])))
    bottom = max(top + 1, min(h, int(content_box[3])))
    cropped = image.crop((left, top, right, bottom))
    target_w, target_h = max(1, int(orig_size[0])), max(1, int(orig_size[1]))
    if cropped.size == (target_w, target_h):
        return cropped
    return cropped.resize((target_w, target_h), resample=_resample_lanczos())
