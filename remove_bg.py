from __future__ import annotations

import io
import argparse
import random
import re
import sys
import traceback
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from rembg import new_session, remove


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
INPUT_DIR = Path("input_files")
OUTPUT_DIR = Path("output_files")
MAX_NAME_LENGTH = 20


@dataclass
class PipelineConfig:
    mode: str = "black"
    model_name: str = "birefnet-general"
    alpha_matting: bool = True
    alpha_matting_foreground_threshold: int = 240
    alpha_matting_background_threshold: int = 10
    alpha_matting_erode_size: int = 2
    post_process_mask: bool = True
    black_threshold: int = 26
    black_softness: int = 22
    black_sat_threshold: int = 46
    black_adaptive_boost: int = 12
    outline_white_threshold: int = 220
    detail_edge_threshold: int = 18
    detail_chroma_threshold: int = 28
    detail_contrast_threshold: int = 16
    edge_smooth_radius: float = 1.2
    edge_despike_strength: float = 0.5
    text_core_alpha_floor: int = 220
    text_preserve_alpha_floor: int = 245
    max_name_length: int = MAX_NAME_LENGTH


class OCRCaptionService:
    def __init__(self) -> None:
        self._ocr_reader = None
        self._caption_pipeline = None

    def _init_ocr(self) -> None:
        if self._ocr_reader is not None:
            return
        try:
            import easyocr  # lazy import

            self._ocr_reader = easyocr.Reader(["ch_sim", "en"], gpu=False)
        except Exception:
            self._ocr_reader = False

    def _init_caption(self) -> None:
        if self._caption_pipeline is not None:
            return
        try:
            from transformers import pipeline  # lazy import

            self._caption_pipeline = pipeline(
                "image-to-text", model="nlpconnect/vit-gpt2-image-captioning"
            )
        except Exception:
            self._caption_pipeline = False

    def detect_text(self, image: Image.Image, min_confidence: float) -> str:
        self._init_ocr()
        if not self._ocr_reader:
            return ""

        rgb = np.array(image.convert("RGB"))
        try:
            results = self._ocr_reader.readtext(rgb, detail=1, paragraph=True)
        except Exception:
            return ""

        texts = []
        for item in results:
            if len(item) >= 3:
                text = str(item[1]).strip()
                conf = float(item[2]) if item[2] is not None else 0.0
                if text and conf >= min_confidence:
                    texts.append(text)

        return " ".join(texts).strip()

    def caption_image(self, image: Image.Image) -> str:
        self._init_caption()
        if not self._caption_pipeline:
            return ""

        try:
            result = self._caption_pipeline(image, max_new_tokens=12)
            if result and isinstance(result, list):
                text = result[0].get("generated_text", "")
                return str(text).strip()
        except Exception:
            return ""

        return ""


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_folders() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def list_input_images() -> list[Path]:
    files = [p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(files, key=lambda p: p.name.lower())


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_filename_base(text: str, max_len: int) -> str:
    if not text:
        return "image"

    text = unicodedata.normalize("NFKC", text)
    text = normalize_spaces(text)
    text = text.replace(" ", "_")
    text = re.sub(r"[\\/:*?\"<>|]+", "", text)
    text = re.sub(r"[^\w\u4e00-\u9fff_-]+", "", text)
    text = re.sub(r"[_-]+", "_", text).strip("_.-")

    if not text:
        return "image"

    return text[:max_len]


def looks_like_garbled(text: str) -> bool:
    if not text:
        return True

    valid_chars = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", text)
    if len(valid_chars) < 2:
        return True

    valid_ratio = len(valid_chars) / max(len(text), 1)
    if valid_ratio < 0.5:
        return True

    unique_ratio = len(set(valid_chars)) / len(valid_chars)
    if unique_ratio < 0.2:
        return True

    return False


def random_safe_base() -> str:
    token = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=6))
    return f"img_{token}"


def unique_output_path(base_name: str, used_names: set[str]) -> Path:
    root = base_name
    candidate = root
    index = 2
    while f"{candidate}.png" in used_names or (OUTPUT_DIR / f"{candidate}.png").exists():
        candidate = f"{root}_{index}"
        index += 1
    used_names.add(f"{candidate}.png")
    return OUTPUT_DIR / f"{candidate}.png"


def anti_halo_refine(rgba: Image.Image) -> Image.Image:
    arr = np.array(rgba, dtype=np.float32)
    if arr.shape[-1] != 4:
        return rgba

    rgb = arr[..., :3]
    alpha = arr[..., 3:4]

    safe_alpha = np.maximum(alpha, 1.0)
    unpremultiplied = np.where(alpha > 0, np.clip(rgb * 255.0 / safe_alpha, 0, 255), rgb)
    edge_mask = (alpha > 0) & (alpha < 255)
    rgb = np.where(edge_mask, unpremultiplied, rgb)

    out = np.concatenate([rgb, alpha], axis=-1).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def finalize_edges(rgba: Image.Image) -> Image.Image:
    arr = np.array(rgba.convert("RGBA"), dtype=np.float32)
    rgb = arr[..., :3]
    alpha = arr[..., 3]

    # Remove tiny spiky artifacts on alpha edges while keeping details.
    alpha_img = Image.fromarray(alpha.astype(np.uint8), mode="L")
    alpha_open = alpha_img.filter(ImageFilter.MinFilter(size=3)).filter(ImageFilter.MaxFilter(size=3))
    alpha_open_arr = np.array(alpha_open, dtype=np.float32)
    alpha_mix = (alpha * (1.0 - 0.5)) + (alpha_open_arr * 0.5)
    alpha_smooth = np.array(
        Image.fromarray(np.clip(alpha_mix, 0, 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=1.2)
        ),
        dtype=np.float32,
    )

    # Black-background color decontamination on semi-transparent edge pixels.
    # If source is composited on black, observed RGB ~= foreground * alpha.
    a = np.clip(alpha_smooth / 255.0, 0.0, 1.0)
    edge = (a > 0.03) & (a < 0.98)
    safe_a = np.maximum(a, 0.08)
    recovered = np.clip(rgb / safe_a[..., None], 0.0, 255.0)
    rgb = np.where(edge[..., None], recovered, rgb)

    out = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha_smooth, 0, 255)]).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def finalize_edges_with_cfg(rgba: Image.Image, cfg: PipelineConfig) -> Image.Image:
    arr = np.array(rgba.convert("RGBA"), dtype=np.float32)
    rgb = arr[..., :3]
    alpha = arr[..., 3]

    alpha_img = Image.fromarray(alpha.astype(np.uint8), mode="L")
    alpha_open = alpha_img.filter(ImageFilter.MinFilter(size=3)).filter(ImageFilter.MaxFilter(size=3))
    alpha_open_arr = np.array(alpha_open, dtype=np.float32)
    k = float(np.clip(cfg.edge_despike_strength, 0.0, 1.0))
    alpha_mix = (alpha * (1.0 - k)) + (alpha_open_arr * k)
    alpha_smooth = np.array(
        Image.fromarray(np.clip(alpha_mix, 0, 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=float(max(0.1, cfg.edge_smooth_radius)))
        ),
        dtype=np.float32,
    )

    a = np.clip(alpha_smooth / 255.0, 0.0, 1.0)
    edge = (a > 0.03) & (a < 0.98)
    safe_a = np.maximum(a, 0.08)
    recovered = np.clip(rgb / safe_a[..., None], 0.0, 255.0)
    rgb = np.where(edge[..., None], recovered, rgb)

    # Extra color smoothing only on edge band to reduce jagged dark contour.
    edge_band = Image.fromarray((edge.astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(radius=1.0))
    edge_w = (np.array(edge_band, dtype=np.float32) / 255.0)[..., None]
    rgb_blur = np.array(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)
    rgb = rgb * (1.0 - edge_w * 0.35) + rgb_blur * (edge_w * 0.35)

    out = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha_smooth, 0, 255)]).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def preserve_text_strokes(src_rgb: Image.Image, cutout_rgba: Image.Image) -> Image.Image:
    src = np.array(src_rgb.convert("RGB"), dtype=np.uint8)
    out = np.array(cutout_rgba.convert("RGBA"), dtype=np.uint8)
    alpha = out[..., 3]

    alpha_img = Image.fromarray(alpha, mode="L")
    expanded_alpha = np.array(alpha_img.filter(ImageFilter.MaxFilter(size=7)), dtype=np.uint8)

    gray = src.mean(axis=2)
    chroma = np.max(src, axis=2) - np.min(src, axis=2)
    detail_candidate = (gray < 70) | (gray > 220) | (chroma > 35)

    # Restrict restoration to a narrow band around predicted foreground.
    # This prevents accidentally restoring fully transparent black background.
    near_foreground = expanded_alpha > 20
    restore_zone = detail_candidate & near_foreground & (alpha < 70)
    edge_zone = near_foreground & (alpha > 0) & (alpha < 180)

    if np.any(restore_zone):
        out[..., :3][restore_zone] = src[restore_zone]
        out[..., 3][restore_zone] = np.maximum(alpha[restore_zone], 190)

    if np.any(edge_zone):
        out[..., 3][edge_zone] = np.maximum(out[..., 3][edge_zone], 120)

    return Image.fromarray(out, mode="RGBA")


def shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros_like(mask)

    y_src_start = max(0, -dy)
    y_src_end = min(h, h - dy)
    x_src_start = max(0, -dx)
    x_src_end = min(w, w - dx)

    y_dst_start = max(0, dy)
    y_dst_end = min(h, h + dy)
    x_dst_start = max(0, dx)
    x_dst_end = min(w, w + dx)

    out[y_dst_start:y_dst_end, x_dst_start:x_dst_end] = mask[y_src_start:y_src_end, x_src_start:x_src_end]
    return out


def connected_black_background_mask(
    rgb: np.ndarray,
    threshold: int,
    softness: int,
    protect_mask: np.ndarray | None = None,
) -> np.ndarray:
    max_channel = np.max(rgb, axis=2)
    min_channel = np.min(rgb, axis=2)
    sat = max_channel - min_channel
    black_like = (max_channel <= min(255, threshold + softness * 2)) & (sat <= 64)
    if protect_mask is not None:
        black_like = black_like & (~protect_mask)

    seeds = np.zeros_like(black_like, dtype=bool)
    seeds[0, :] = black_like[0, :]
    seeds[-1, :] = black_like[-1, :]
    seeds[:, 0] = black_like[:, 0]
    seeds[:, -1] = black_like[:, -1]

    bg = seeds.copy()
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    while True:
        grown = bg.copy()
        for dy, dx in neighbors:
            grown |= shift_mask(bg, dy, dx)
        grown &= black_like
        if np.array_equal(grown, bg):
            break
        bg = grown

    return bg


def include_enclosed_black_regions(
    rgb: np.ndarray,
    base_bg_mask: np.ndarray,
    black_threshold: int,
    white_threshold: int,
    detail_protect_mask: np.ndarray | None = None,
    enabled: bool = False,
) -> np.ndarray:
    if not enabled:
        return base_bg_mask
    h, w, _ = rgb.shape
    max_channel = np.max(rgb, axis=2)

    black_like = max_channel <= min(255, black_threshold + 8)
    candidates = black_like & (~base_bg_mask)
    visited = np.zeros((h, w), dtype=bool)
    result = base_bg_mask.copy()

    neighbors4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    ys, xs = np.where(candidates)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx] or not candidates[sy, sx]:
            continue

        stack = [(sy, sx)]
        visited[sy, sx] = True
        component: list[tuple[int, int]] = []
        border_touch = False
        boundary_count = 0
        white_boundary_count = 0

        while stack:
            y, x = stack.pop()
            component.append((y, x))

            if y == 0 or y == h - 1 or x == 0 or x == w - 1:
                border_touch = True

            for dy, dx in neighbors4:
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue

                if candidates[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
                elif not candidates[ny, nx]:
                    boundary_count += 1
                    if max_channel[ny, nx] >= white_threshold:
                        white_boundary_count += 1

        if border_touch:
            continue

        area = len(component)
        if area < 24:
            continue

        if detail_protect_mask is not None:
            detail_hits = sum(1 for y, x in component if detail_protect_mask[y, x])
            detail_ratio = detail_hits / area
            if detail_ratio >= 0.16:
                continue

        white_ratio = white_boundary_count / max(boundary_count, 1)
        if white_ratio >= 0.28:
            for y, x in component:
                result[y, x] = True

    return result


def compute_black_background_analysis(
    rgb: np.ndarray,
    cfg: PipelineConfig,
    allow_enclosed_black_cleanup: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    rgb = np.array(rgb, dtype=np.uint8)
    max_channel = np.max(rgb, axis=2).astype(np.float32)
    min_channel = np.min(rgb, axis=2).astype(np.float32)
    sat = max_channel - min_channel
    gray = rgb.mean(axis=2).astype(np.float32)

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge_strength = gx + gy

    gray_img = Image.fromarray(gray.astype(np.uint8), mode="L")
    blur = np.array(gray_img.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32)
    local_contrast = np.abs(gray - blur)

    detail_protect_mask = (
        (edge_strength >= float(max(8, cfg.detail_edge_threshold - 4)))
        | (sat >= float(max(8, cfg.detail_chroma_threshold - 10)))
        | (local_contrast >= float(max(6, cfg.detail_contrast_threshold - 4)))
    )
    detail_protect_u8 = np.array(
        Image.fromarray((detail_protect_mask.astype(np.uint8) * 255), mode="L").filter(ImageFilter.MaxFilter(size=3)),
        dtype=np.uint8,
    )
    detail_protect_mask = detail_protect_u8 > 0

    # Adaptive threshold from border pixels (helps with slightly lifted dark backgrounds)
    border = np.concatenate([
        max_channel[0, :],
        max_channel[-1, :],
        max_channel[:, 0],
        max_channel[:, -1],
    ])
    adaptive = int(np.percentile(border, 90)) + cfg.black_adaptive_boost
    effective_threshold = max(cfg.black_threshold, min(80, adaptive))

    bg_mask = connected_black_background_mask(
        rgb,
        effective_threshold,
        cfg.black_softness,
        protect_mask=detail_protect_mask,
    )
    bg_mask = include_enclosed_black_regions(
        rgb,
        bg_mask,
        black_threshold=effective_threshold,
        white_threshold=cfg.outline_white_threshold,
        detail_protect_mask=detail_protect_mask,
        enabled=allow_enclosed_black_cleanup,
    )

    denom = max(float(cfg.black_softness), 1.0)
    alpha_bg = np.clip((max_channel - float(effective_threshold)) / denom, 0.0, 1.0) * 255.0

    # Prefer removing low-saturation dark background more aggressively
    dark_low_sat = (max_channel <= float(effective_threshold + cfg.black_softness)) & (
        sat <= float(cfg.black_sat_threshold)
    )
    alpha_bg[dark_low_sat] = np.minimum(alpha_bg[dark_low_sat], 36.0)

    alpha = np.full(max_channel.shape, 255.0, dtype=np.float32)
    alpha[bg_mask] = alpha_bg[bg_mask]

    alpha_img = Image.fromarray(alpha.astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
    alpha_u8 = np.array(alpha_img, dtype=np.uint8)

    return bg_mask, alpha_u8, effective_threshold


def remove_black_background(input_image: Image.Image, cfg: PipelineConfig) -> Image.Image:
    rgb = np.array(input_image.convert("RGB"), dtype=np.uint8)
    _, alpha_u8, _ = compute_black_background_analysis(rgb, cfg, allow_enclosed_black_cleanup=False)

    out = np.dstack([rgb, alpha_u8])
    return Image.fromarray(out, mode="RGBA")


def build_text_stroke_core_mask(
    rgb: np.ndarray,
    ai_alpha: np.ndarray,
    detail_mask: np.ndarray,
    effective_black_threshold: int,
) -> np.ndarray:
    gray = rgb.mean(axis=2).astype(np.float32)
    max_channel = np.max(rgb, axis=2).astype(np.float32)

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge_strength = gx + gy

    near_black = max_channel <= float(min(255, effective_black_threshold + 20))
    high_edge = edge_strength >= 16.0

    near_foreground = ai_alpha >= 26
    core = near_black & high_edge & detail_mask & near_foreground

    core_u8 = (core.astype(np.uint8) * 255)
    core_u8 = np.array(Image.fromarray(core_u8, mode="L").filter(ImageFilter.MaxFilter(size=5)), dtype=np.uint8)
    return core_u8 > 0


def preserve_text_color_integrity(src_rgb: np.ndarray, rgba: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    out = np.array(rgba, dtype=np.uint8)
    alpha = out[..., 3]

    gray = src_rgb.mean(axis=2).astype(np.float32)
    mx = np.max(src_rgb, axis=2).astype(np.float32)
    mn = np.min(src_rgb, axis=2).astype(np.float32)
    sat = mx - mn

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge_strength = gx + gy

    stroke_candidate = (edge_strength >= 14.0) & ((mx <= 78.0) | (sat >= 30.0))
    near_fg = np.array(
        Image.fromarray((alpha > 10).astype(np.uint8) * 255, mode="L").filter(ImageFilter.MaxFilter(size=7)),
        dtype=np.uint8,
    ) > 0

    # Grow stroke seeds into solid text interiors while staying inside likely text-color region.
    seed = stroke_candidate & near_fg
    fill_candidate = near_fg & ((mx <= 105.0) | (sat >= 20.0))
    preserve_mask = seed.copy()
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for _ in range(18):
        grown = preserve_mask.copy()
        for dy, dx in neighbors:
            grown |= shift_mask(preserve_mask, dy, dx)
        preserve_mask = grown & fill_candidate

    preserve_u8 = (preserve_mask.astype(np.uint8) * 255)
    preserve_u8 = np.array(Image.fromarray(preserve_u8, mode="L").filter(ImageFilter.MaxFilter(size=5)), dtype=np.uint8)
    preserve_u8 = np.array(Image.fromarray(preserve_u8, mode="L").filter(ImageFilter.MinFilter(size=3)), dtype=np.uint8)
    preserve_mask = preserve_u8 > 0

    if np.any(preserve_mask):
        floor = int(max(0, min(255, cfg.text_preserve_alpha_floor)))
        out[..., :3][preserve_mask] = src_rgb[preserve_mask]
        out[..., 3][preserve_mask] = np.maximum(out[..., 3][preserve_mask], floor)

        # Ensure text interior stays visually solid.
        solid_mask = preserve_mask & (edge_strength < 20.0)
        out[..., 3][solid_mask] = np.maximum(out[..., 3][solid_mask], 252)

    return out


def build_detail_protection_mask(rgb: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    gray = rgb.mean(axis=2).astype(np.float32)

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge_strength = gx + gy

    chroma = (np.max(rgb, axis=2) - np.min(rgb, axis=2)).astype(np.float32)

    gray_img = Image.fromarray(gray.astype(np.uint8), mode="L")
    blur = np.array(gray_img.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32)
    local_contrast = np.abs(gray - blur)

    detail = (
        (edge_strength >= float(cfg.detail_edge_threshold))
        | (chroma >= float(cfg.detail_chroma_threshold))
        | (local_contrast >= float(cfg.detail_contrast_threshold))
    )

    detail_u8 = (detail.astype(np.uint8) * 255)
    detail_u8 = np.array(Image.fromarray(detail_u8, mode="L").filter(ImageFilter.MaxFilter(size=5)), dtype=np.uint8)
    return detail_u8 > 0


def remove_hybrid_background(input_image: Image.Image, session, cfg: PipelineConfig, aggressive: bool) -> Image.Image:
    ai = remove_background_ai(input_image, session, cfg)

    ai_arr = np.array(ai, dtype=np.uint8)
    src_arr = np.array(input_image.convert("RGB"), dtype=np.uint8)

    bg_mask, black_alpha, effective_black_threshold = compute_black_background_analysis(
        src_arr,
        cfg,
        allow_enclosed_black_cleanup=aggressive,
    )

    ai_alpha = ai_arr[..., 3].astype(np.uint8)

    detail_mask = build_detail_protection_mask(src_arr, cfg)
    text_core_mask = build_text_stroke_core_mask(
        src_arr,
        ai_alpha,
        detail_mask,
        effective_black_threshold,
    )

    combined_alpha = ai_alpha.copy()
    low_conf = ai_alpha < 170
    preserve_zone = low_conf & detail_mask
    clean_zone = low_conf & (~detail_mask)

    # Keep details (text/symbol strokes) from being erased.
    combined_alpha[preserve_zone] = np.maximum(ai_alpha[preserve_zone], black_alpha[preserve_zone])

    # In non-detail low-confidence areas, treat as likely background.
    if aggressive:
        combined_alpha[clean_zone] = np.minimum(ai_alpha[clean_zone], black_alpha[clean_zone])
    else:
        combined_alpha[clean_zone] = np.minimum(
            np.maximum(ai_alpha[clean_zone], 8),
            np.maximum(black_alpha[clean_zone], 8),
        )

    # Guardrail only on connected border background, not all dark pixels.
    max_channel = np.max(src_arr, axis=2)
    very_dark = max_channel < max(0, effective_black_threshold - 4)
    very_dark_bg = very_dark & bg_mask
    combined_alpha[very_dark_bg] = np.minimum(combined_alpha[very_dark_bg], black_alpha[very_dark_bg])

    # Preserve dark text core pixels (e.g. black glyphs with white outline).
    text_core_floor = int(max(0, min(255, cfg.text_core_alpha_floor)))
    combined_alpha[text_core_mask] = np.maximum(combined_alpha[text_core_mask], text_core_floor)

    detail_floor = 150 if aggressive else 185
    combined_alpha[detail_mask] = np.maximum(combined_alpha[detail_mask], detail_floor)

    out = np.dstack([src_arr, combined_alpha])
    return Image.fromarray(out.astype(np.uint8), mode="RGBA")


def remove_background_ai(input_image: Image.Image, session, cfg: PipelineConfig) -> Image.Image:
    buf = io.BytesIO()
    input_image.save(buf, format="PNG")
    data = buf.getvalue()

    result_bytes = remove(
        data,
        session=session,
        alpha_matting=cfg.alpha_matting,
        alpha_matting_foreground_threshold=cfg.alpha_matting_foreground_threshold,
        alpha_matting_background_threshold=cfg.alpha_matting_background_threshold,
        alpha_matting_erode_size=cfg.alpha_matting_erode_size,
        post_process_mask=cfg.post_process_mask,
    )
    output = Image.open(io.BytesIO(result_bytes)).convert("RGBA")
    output = anti_halo_refine(output)
    return preserve_text_strokes(input_image, output)


def remove_background(input_image: Image.Image, session, cfg: PipelineConfig) -> Image.Image:
    src_rgb = np.array(input_image.convert("RGB"), dtype=np.uint8)

    if cfg.mode == "black":
        result = finalize_edges_with_cfg(remove_black_background(input_image, cfg), cfg)
        result_arr = preserve_text_color_integrity(src_rgb, np.array(result.convert("RGBA"), dtype=np.uint8), cfg)
        return Image.fromarray(result_arr, mode="RGBA")
    if cfg.mode == "hybrid":
        result = finalize_edges_with_cfg(remove_hybrid_background(input_image, session, cfg, aggressive=False), cfg)
        result_arr = preserve_text_color_integrity(src_rgb, np.array(result.convert("RGBA"), dtype=np.uint8), cfg)
        return Image.fromarray(result_arr, mode="RGBA")
    if cfg.mode == "hybrid-safe":
        result = finalize_edges_with_cfg(remove_hybrid_background(input_image, session, cfg, aggressive=False), cfg)
        result_arr = preserve_text_color_integrity(src_rgb, np.array(result.convert("RGBA"), dtype=np.uint8), cfg)
        return Image.fromarray(result_arr, mode="RGBA")
    if cfg.mode == "hybrid-clean":
        result = finalize_edges_with_cfg(remove_hybrid_background(input_image, session, cfg, aggressive=True), cfg)
        result_arr = preserve_text_color_integrity(src_rgb, np.array(result.convert("RGBA"), dtype=np.uint8), cfg)
        return Image.fromarray(result_arr, mode="RGBA")
    result = finalize_edges_with_cfg(remove_background_ai(input_image, session, cfg), cfg)
    result_arr = preserve_text_color_integrity(src_rgb, np.array(result.convert("RGBA"), dtype=np.uint8), cfg)
    return Image.fromarray(result_arr, mode="RGBA")


def generate_output_basename() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    token = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=2))
    return f"img_{timestamp}_{token}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch AI background removal")
    parser.add_argument(
        "--mode",
        choices=["black", "ai", "hybrid", "hybrid-safe", "hybrid-clean"],
        default="black",
        help="Background removal mode",
    )
    parser.add_argument("--model", default="birefnet-general", help="Segmentation model name")
    parser.add_argument("--fg-threshold", type=int, default=240, help="Alpha matting foreground threshold")
    parser.add_argument("--bg-threshold", type=int, default=10, help="Alpha matting background threshold")
    parser.add_argument("--erode-size", type=int, default=2, help="Alpha matting erode size")
    parser.add_argument("--black-threshold", type=int, default=26, help="Black background threshold (0-255)")
    parser.add_argument("--black-softness", type=int, default=22, help="Black edge softness (1-255)")
    parser.add_argument("--black-sat-threshold", type=int, default=46, help="Low-saturation threshold for dark background (0-255)")
    parser.add_argument("--black-adaptive-boost", type=int, default=12, help="Adaptive boost from border darkness (0-64)")
    parser.add_argument("--detail-edge-threshold", type=int, default=18, help="Edge threshold for text/symbol protection")
    parser.add_argument("--detail-chroma-threshold", type=int, default=28, help="Chroma threshold for colorful detail protection")
    parser.add_argument("--detail-contrast-threshold", type=int, default=16, help="Local contrast threshold for detail protection")
    parser.add_argument("--edge-smooth-radius", type=float, default=1.2, help="Edge alpha smoothing radius")
    parser.add_argument("--edge-despike-strength", type=float, default=0.5, help="Edge despike strength (0-1)")
    parser.add_argument("--text-core-alpha-floor", type=int, default=220, help="Minimum alpha for protected dark text core (0-255)")
    parser.add_argument("--text-preserve-alpha-floor", type=int, default=245, help="Minimum alpha for preserved text strokes after refinement (0-255)")
    parser.add_argument(
        "--outline-white-threshold",
        type=int,
        default=220,
        help="White outline threshold for enclosed black cleanup (0-255)",
    )
    return parser.parse_args()


def save_png_with_metadata(image: Image.Image, output_path: Path, src_info: dict) -> None:
    save_kwargs = {"format": "PNG", "optimize": False}
    if "dpi" in src_info and isinstance(src_info["dpi"], tuple):
        save_kwargs["dpi"] = src_info["dpi"]
    image.save(output_path, **save_kwargs)


def process_one(
    idx: int,
    total: int,
    image_path: Path,
    session,
    cfg: PipelineConfig,
    used_names: set[str],
) -> None:
    log(f"[{idx}/{total}] Processing {image_path.name}")
    try:
        with Image.open(image_path) as src:
            src = ImageOps.exif_transpose(src)
            src_info = dict(src.info)
            src_rgb = src.convert("RGB")

        log(f"[{idx}/{total}] Removing background...")
        cutout = remove_background(src_rgb, session, cfg)

        log(f"[{idx}/{total}] Generating filename...")
        name_base = generate_output_basename()
        output_path = unique_output_path(name_base, used_names)

        save_png_with_metadata(cutout, output_path, src_info)
        log(f"[{idx}/{total}] Export completed -> {output_path.name}")
    except Exception as exc:
        log(f"[{idx}/{total}] Failed: {image_path.name} ({exc})")
        traceback.print_exc()


def main() -> int:
    args = parse_args()
    ensure_folders()
    files = list_input_images()

    if not files:
        log("No supported images found in input_files/. Supported: jpg, jpeg, png, webp")
        return 0

    cfg = PipelineConfig(
        mode=args.mode,
        model_name=args.model,
        alpha_matting_foreground_threshold=args.fg_threshold,
        alpha_matting_background_threshold=args.bg_threshold,
        alpha_matting_erode_size=max(0, args.erode_size),
        black_threshold=max(0, min(255, args.black_threshold)),
        black_softness=max(1, min(255, args.black_softness)),
        black_sat_threshold=max(0, min(255, args.black_sat_threshold)),
        black_adaptive_boost=max(0, min(64, args.black_adaptive_boost)),
        outline_white_threshold=max(0, min(255, args.outline_white_threshold)),
        detail_edge_threshold=max(1, min(255, args.detail_edge_threshold)),
        detail_chroma_threshold=max(1, min(255, args.detail_chroma_threshold)),
        detail_contrast_threshold=max(1, min(255, args.detail_contrast_threshold)),
        edge_smooth_radius=max(0.1, min(5.0, args.edge_smooth_radius)),
        edge_despike_strength=max(0.0, min(1.0, args.edge_despike_strength)),
        text_core_alpha_floor=max(0, min(255, args.text_core_alpha_floor)),
        text_preserve_alpha_floor=max(0, min(255, args.text_preserve_alpha_floor)),
    )
    session = None
    if cfg.mode in {"ai", "hybrid", "hybrid-safe", "hybrid-clean"}:
        log(f"Loading segmentation model: {cfg.model_name}")
        try:
            session = new_session(cfg.model_name)
        except Exception:
            log("Failed to load BiRefNet model, fallback to u2net")
            session = new_session("u2net")
    else:
        log(
            "Using black-background mode "
            f"(threshold={cfg.black_threshold}, softness={cfg.black_softness}, "
            f"sat_threshold={cfg.black_sat_threshold}, adaptive_boost={cfg.black_adaptive_boost})"
        )

    used_names: set[str] = set()
    total = len(files)

    for i, path in enumerate(files, start=1):
        process_one(i, total, path, session, cfg, used_names)

    log("All done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
