"""Personalized fashion recommendation engine for the AI Virtual Fitting Room.

Combines:
1. Garment color harmony (HSV color wheel + neutral anchors + visual color extraction for 'Studio' items)
2. Category & occasion/season pairing (Tops <-> Bottoms, Smart Casual, Casual, Winter, Kids)
3. Computer-Vision / Image-Processing personalization (`body_profile` build cues + ambient/skin luminance)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Canonical color family profiles: (family, warmth, brightness_01, is_neutral)
_COLOR_FAMILY_PROFILES: dict[str, tuple[str, str, float, bool]] = {
    "black": ("black", "neutral", 0.08, True),
    "charcoal": ("charcoal", "cool", 0.22, True),
    "grey": ("grey", "neutral", 0.55, True),
    "gray": ("grey", "neutral", 0.55, True),
    "silver": ("grey", "cool", 0.72, True),
    "white": ("white", "neutral", 0.95, True),
    "off white": ("beige", "warm", 0.88, True),
    "cream": ("beige", "warm", 0.85, True),
    "beige": ("beige", "warm", 0.76, True),
    "khaki": ("beige", "warm", 0.68, True),
    "tan": ("brown", "warm", 0.58, True),
    "brown": ("brown", "warm", 0.36, True),
    "coffee": ("brown", "warm", 0.28, True),
    "navy": ("navy", "cool", 0.22, True),
    "dark indigo": ("navy", "cool", 0.24, True),
    "indigo": ("navy", "cool", 0.30, True),
    "royal blue": ("blue", "cool", 0.48, False),
    "blue": ("blue", "cool", 0.56, False),
    "teal": ("blue", "cool", 0.45, False),
    "turquoise": ("blue", "cool", 0.65, False),
    "olive": ("olive", "warm", 0.40, False),
    "green": ("green", "cool", 0.48, False),
    "burgundy": ("burgundy", "warm", 0.28, False),
    "maroon": ("burgundy", "warm", 0.30, False),
    "red": ("red", "warm", 0.50, False),
    "rust": ("orange", "warm", 0.46, False),
    "orange": ("orange", "warm", 0.62, False),
    "peach": ("orange", "warm", 0.78, False),
    "yellow": ("yellow", "warm", 0.82, False),
    "mustard": ("yellow", "warm", 0.66, False),
    "gold": ("yellow", "warm", 0.72, False),
    "lavender": ("lavender", "cool", 0.72, False),
    "purple": ("lavender", "cool", 0.44, False),
    "magenta": ("pink", "cool", 0.54, False),
    "pink": ("pink", "warm", 0.76, False),
}

# Classic color-wheel & menswear/womenswear harmony affinity table [0.0 .. 1.0]
_PAIR_AFFINITY: dict[tuple[str, str], float] = {
    ("olive", "navy"): 0.96,
    ("olive", "charcoal"): 0.94,
    ("olive", "black"): 0.92,
    ("olive", "beige"): 0.93,
    ("olive", "white"): 0.90,
    ("burgundy", "navy"): 0.95,
    ("burgundy", "charcoal"): 0.96,
    ("burgundy", "black"): 0.93,
    ("burgundy", "grey"): 0.90,
    ("burgundy", "beige"): 0.89,
    ("blue", "navy"): 0.92,
    ("blue", "charcoal"): 0.93,
    ("blue", "beige"): 0.94,
    ("blue", "grey"): 0.89,
    ("blue", "white"): 0.92,
    ("blue", "black"): 0.88,
    ("lavender", "navy"): 0.95,
    ("lavender", "charcoal"): 0.90,
    ("lavender", "white"): 0.93,
    ("lavender", "grey"): 0.91,
    ("red", "black"): 0.92,
    ("red", "navy"): 0.91,
    ("red", "charcoal"): 0.90,
    ("red", "beige"): 0.87,
    ("green", "navy"): 0.89,
    ("green", "beige"): 0.92,
    ("green", "black"): 0.89,
    ("pink", "navy"): 0.92,
    ("pink", "grey"): 0.90,
    ("pink", "white"): 0.91,
    ("yellow", "navy"): 0.93,
    ("yellow", "black"): 0.88,
    ("brown", "beige"): 0.91,
    ("brown", "navy"): 0.90,
    ("brown", "white"): 0.90,
}

_OCCASION_ARTICLES: dict[str, set[str]] = {
    "winter": {"sweatshirts", "sweaters", "jackets", "blazers", "jeans", "trousers"},
    "smart_casual": {"shirts", "blazers", "sweaters", "trousers", "waistcoat", "dresses", "kurtas"},
    "casual": {"tshirts", "sweatshirts", "tops", "jeans", "shorts", "track pants", "capris"},
    "formal": {"shirts", "blazers", "trousers", "waistcoat", "dresses"},
}


@dataclass(frozen=True)
class ColorProfile:
    family: str
    warmth: str
    brightness: float
    is_neutral: bool
    display_name: str


def parse_color_name(color_str: str) -> ColorProfile | None:
    """Resolve catalog color strings (including compound shades) to a canonical ColorProfile."""
    raw = (color_str or "").strip()
    norm = raw.casefold()
    if not norm or norm in {"studio", "unknown", "na", "n/a", "multi"}:
        return None

    # Prefer longest matching key first (e.g., 'dark indigo' before 'indigo', 'olive green' before 'green')
    for key in sorted(_COLOR_FAMILY_PROFILES.keys(), key=len, reverse=True):
        if key in norm:
            fam, warmth, lum, neutral = _COLOR_FAMILY_PROFILES[key]
            return ColorProfile(
                family=fam,
                warmth=warmth,
                brightness=lum,
                is_neutral=neutral,
                display_name=raw,
            )
    return None


def _classify_hsv(h_deg: float, s_01: float, v_01: float) -> ColorProfile:
    """Classify OpenCV-converted HSV (h: 0..360, s: 0..1, v: 0..1) into a ColorProfile."""
    if v_01 < 0.17:
        return ColorProfile("black", "neutral", v_01, True, "Black")
    if s_01 < 0.16:
        if v_01 > 0.82:
            return ColorProfile("white", "neutral", v_01, True, "White")
        if v_01 < 0.36:
            return ColorProfile("charcoal", "cool", v_01, True, "Charcoal")
        return ColorProfile("grey", "neutral", v_01, True, "Grey")

    if h_deg < 15 or h_deg >= 342:
        if v_01 < 0.42:
            return ColorProfile("burgundy", "warm", v_01, False, "Burgundy")
        if s_01 < 0.45 and v_01 > 0.68:
            return ColorProfile("pink", "warm", v_01, False, "Pink")
        return ColorProfile("red", "warm", v_01, False, "Red")
    if 15 <= h_deg < 42:
        if s_01 < 0.45 and v_01 > 0.58:
            return ColorProfile("beige", "warm", v_01, True, "Beige")
        if v_01 < 0.48:
            return ColorProfile("brown", "warm", v_01, True, "Brown")
        return ColorProfile("orange", "warm", v_01, False, "Orange")
    if 42 <= h_deg < 66:
        if s_01 < 0.42:
            return ColorProfile("olive", "warm", v_01, False, "Olive")
        return ColorProfile("yellow", "warm", v_01, False, "Yellow")
    if 66 <= h_deg < 158:
        if s_01 < 0.48 and v_01 < 0.55:
            return ColorProfile("olive", "warm", v_01, False, "Olive")
        return ColorProfile("green", "cool", v_01, False, "Green")
    if 158 <= h_deg < 252:
        if v_01 < 0.36:
            return ColorProfile("navy", "cool", v_01, True, "Navy")
        return ColorProfile("blue", "cool", v_01, False, "Blue")
    if 252 <= h_deg < 300:
        return ColorProfile("lavender", "cool", v_01, False, "Lavender")
    return ColorProfile("pink", "cool", v_01, False, "Pink")


def analyze_user_tone(frame_bgr: np.ndarray | None) -> dict[str, Any]:
    """Extract lightweight ambient lighting & undertone cues from a user frame (<1 ms)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return {"brightness": "balanced", "undertone": "neutral", "mean_luma": 128.0}

    h, w = frame_bgr.shape[:2]
    # Sample upper-center ROI (face/upper torso region) downsampled cleanly
    roi = frame_bgr[h // 8 : (5 * h) // 8, w // 4 : (3 * w) // 4]
    if roi.size == 0:
        roi = frame_bgr
    small = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean_l = float(np.mean(lab[:, :, 0]))
    mean_a = float(np.mean(lab[:, :, 1])) - 128.0
    mean_b = float(np.mean(lab[:, :, 2])) - 128.0

    if mean_l < 95.0:
        brightness = "low_light"
    elif mean_l > 165.0:
        brightness = "bright"
    else:
        brightness = "balanced"

    if mean_b > 6.0 or mean_a > 5.0:
        undertone = "warm"
    elif mean_b < -4.0:
        undertone = "cool"
    else:
        undertone = "neutral"

    return {
        "brightness": brightness,
        "undertone": undertone,
        "mean_luma": round(mean_l, 1),
    }


def _color_pair_score(a: ColorProfile, b: ColorProfile) -> tuple[float, str]:
    """Compute [0..1] sartorial color compatibility and a human-readable harmony label."""
    if a.family == b.family:
        if a.is_neutral and abs(a.brightness - b.brightness) >= 0.15:
            return 0.86, "Tonal Neutral"
        if a.is_neutral:
            return 0.74, "Monochrome Neutral"
        return 0.42, "Match-Clash Risk"

    pair_ab = _PAIR_AFFINITY.get((a.family, b.family))
    pair_ba = _PAIR_AFFINITY.get((b.family, a.family))
    if pair_ab is not None or pair_ba is not None:
        base = max(pair_ab or 0.0, pair_ba or 0.0)
        return base, "Curated Color Pairing"

    lum_contrast = abs(a.brightness - b.brightness)
    if a.is_neutral or b.is_neutral:
        score = 0.78 + 0.16 * min(1.0, lum_contrast / 0.65)
        label = "High-Contrast Neutral" if lum_contrast >= 0.35 else "Balanced Neutral"
        return round(min(0.95, score), 3), label

    if a.warmth == b.warmth:
        return round(0.68 + 0.12 * min(1.0, lum_contrast / 0.5), 3), "Analogous Harmony"
    return round(0.72 + 0.14 * min(1.0, lum_contrast / 0.55), 3), "Complementary Contrast"


class FashionRecommendationEngine:
    """Recommends complementary garments, complete outfits, and similar pieces from the catalog."""

    def __init__(self, loader: Any) -> None:
        self.loader = loader
        self._color_cache: dict[str, ColorProfile] = {}

    def _get_item_color(self, item: Any) -> ColorProfile:
        pid = str(item.product_id)
        if pid in self._color_cache:
            return self._color_cache[pid]

        parsed = parse_color_name(getattr(item, "color", ""))
        if parsed is not None:
            self._color_cache[pid] = parsed
            return parsed

        # Visually infer dominant garment color for 'Studio' or 'Unknown' catalog items
        img_path = Path(item.image_path)
        if img_path.is_file():
            raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if raw is not None and raw.size > 0:
                thumb = cv2.resize(raw, (64, 64), interpolation=cv2.INTER_AREA)
                if thumb.ndim == 2:
                    bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
                    fg = thumb < 240
                elif thumb.shape[2] == 4:
                    fg = thumb[:, :, 3] >= 128
                    bgr = thumb[:, :, :3]
                else:
                    bgr = thumb[:, :, :3]
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    fg = gray < 240
                if np.count_nonzero(fg) >= 16:
                    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                    fg_hsv = hsv[fg]
                    med_h = float(np.median(fg_hsv[:, 0])) * 2.0
                    med_s = float(np.median(fg_hsv[:, 1])) / 255.0
                    med_v = float(np.median(fg_hsv[:, 2])) / 255.0
                    prof = _classify_hsv(med_h, med_s, med_v)
                    self._color_cache[pid] = prof
                    return prof

        fallback = ColorProfile("grey", "neutral", 0.5, True, "Neutral")
        self._color_cache[pid] = fallback
        return fallback

    def _personalization_bonus(
        self,
        item: Any,
        color_prof: ColorProfile,
        body_profile: dict[str, Any] | None,
        user_tone: dict[str, Any] | None,
        occasion: str,
    ) -> tuple[float, list[str]]:
        """Score occasion alignment, body-build fit tips, and ambient/complexion tone cues."""
        bonus = 0.0
        reasons: list[str] = []

        if getattr(item, "is_hd", False):
            bonus += 0.08

        occ = (occasion or "all").strip().casefold()
        art = str(getattr(item, "article_type", "")).strip().casefold()
        if occ in _OCCASION_ARTICLES and art in _OCCASION_ARTICLES[occ]:
            bonus += 0.10
            reasons.append(f"Fits {occ.replace('_', ' ')} styling")

        build = str((body_profile or {}).get("body_scale_category", "")).strip().casefold()
        if build == "slim":
            if art in {"sweaters", "sweatshirts", "jackets", "blazers"}:
                bonus += 0.05
                reasons.append("adds structured volume for slim frame")
            elif art in {"jeans", "trousers"}:
                bonus += 0.03
        elif build == "broad":
            if color_prof.brightness <= 0.45 or art in {"shirts", "tshirts", "trousers"}:
                bonus += 0.05
                reasons.append("clean tailored drape for broader shoulders")

        if user_tone:
            ut = user_tone.get("undertone", "neutral")
            br = user_tone.get("brightness", "balanced")
            if ut != "neutral" and (color_prof.warmth == ut or color_prof.is_neutral):
                bonus += 0.04
                reasons.append(f"complements {ut} lighting tone")
            if br == "low_light" and color_prof.brightness >= 0.45:
                bonus += 0.03

        return bonus, reasons

    def _serialize_item(self, item: Any, color_prof: ColorProfile) -> dict[str, Any]:
        return {
            "product_id": item.product_id,
            "product_name": item.product_name,
            "target_category": item.target_category,
            "clothing_type": item.clothing_type,
            "article_type": item.article_type,
            "color": item.color,
            "resolved_color": color_prof.display_name,
            "color_family": color_prof.family,
            "is_hd": item.is_hd,
            "image_url": f"/api/catalog/image/{item.product_id}",
        }

    def recommend_complementary(
        self,
        *,
        active_top_id: str | None = None,
        active_bottom_id: str | None = None,
        category: str | None = None,
        occasion: str = "all",
        hd_only: bool = True,
        limit: int = 6,
        body_profile: dict[str, Any] | None = None,
        user_tone: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Recommend complementary pieces that pair harmoniously with the user's active garment."""
        anchor_item = None
        target_type = "Bottoms"
        if active_top_id and not str(active_top_id).startswith("CUSTOM_"):
            try:
                anchor_item = self.loader.get_item(active_top_id)
                target_type = "Bottoms"
            except KeyError:
                anchor_item = None
        if anchor_item is None and active_bottom_id and not str(active_bottom_id).startswith("CUSTOM_"):
            try:
                anchor_item = self.loader.get_item(active_bottom_id)
                target_type = "Tops"
            except KeyError:
                anchor_item = None

        eff_cat = category if (category and category.casefold() != "all") else (
            anchor_item.target_category if anchor_item is not None else None
        )
        candidates = self.loader.list_items(
            target_category=eff_cat,
            clothing_type=target_type,
            hd_only=hd_only,
        )
        # Expand beyond HD-only automatically if a category has no HD bottoms/tops
        if not candidates and hd_only:
            candidates = self.loader.list_items(
                target_category=eff_cat,
                clothing_type=target_type,
                hd_only=False,
            )
        if not candidates:
            candidates = self.loader.list_items(clothing_type=target_type, hd_only=False)

        anchor_color = (
            self._get_item_color(anchor_item)
            if anchor_item is not None
            else ColorProfile("navy", "cool", 0.25, True, "Navy")
        )

        scored: list[tuple[float, dict[str, Any]]] = []
        for cand in candidates[:400]:
            if anchor_item is not None and cand.product_id == anchor_item.product_id:
                continue
            cand_color = self._get_item_color(cand)
            pair_score, harmony_tag = _color_pair_score(anchor_color, cand_color)
            bonus, extra_reasons = self._personalization_bonus(
                cand, cand_color, body_profile, user_tone, occasion
            )
            final_score = min(0.99, 0.78 * pair_score + bonus)
            reason_parts = [f"{harmony_tag}: {cand_color.display_name} pairs with {anchor_color.display_name}"]
            if extra_reasons:
                reason_parts.append("; ".join(extra_reasons))
            scored.append(
                (
                    final_score,
                    {
                        **self._serialize_item(cand, cand_color),
                        "compatibility_score": int(round(final_score * 100)),
                        "harmony_tag": harmony_tag,
                        "reason": " — ".join(reason_parts),
                    },
                )
            )

        scored.sort(key=lambda kv: (-kv[0], not kv[1]["is_hd"], kv[1]["product_id"]))
        top_n = [entry for _, entry in scored[: max(1, min(20, int(limit)))]]
        return {
            "anchor_product_id": anchor_item.product_id if anchor_item is not None else None,
            "recommended_slot": "bottom" if target_type == "Bottoms" else "top",
            "target_category": eff_cat or "All",
            "occasion": occasion,
            "personalization": {
                "body_build": (body_profile or {}).get("body_scale_category", "unknown"),
                "user_tone": user_tone or {},
            },
            "recommendations": top_n,
        }

    def recommend_outfits(
        self,
        *,
        category: str | None = None,
        occasion: str = "all",
        preferred_color: str | None = None,
        hd_only: bool = True,
        limit: int = 5,
        body_profile: dict[str, Any] | None = None,
        user_tone: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate complete ranked Top + Bottom outfit recommendations."""
        eff_cat = None if (not category or category.casefold() == "all") else category
        tops = self.loader.list_items(
            target_category=eff_cat,
            clothing_type="Tops",
            color=None if (not preferred_color or preferred_color.casefold() == "all") else preferred_color,
            hd_only=hd_only,
        )
        if not tops:
            tops = self.loader.list_items(target_category=eff_cat, clothing_type="Tops", hd_only=False)

        bottoms = self.loader.list_items(
            target_category=eff_cat,
            clothing_type="Bottoms",
            hd_only=hd_only,
        )
        if not bottoms:
            bottoms = self.loader.list_items(target_category=eff_cat, clothing_type="Bottoms", hd_only=False)

        # Pair within matching target_category where possible
        pairs: list[tuple[float, dict[str, Any]]] = []
        for t in tops[:80]:
            t_col = self._get_item_color(t)
            t_bonus, t_reasons = self._personalization_bonus(t, t_col, body_profile, user_tone, occasion)
            matching_bottoms = [b for b in bottoms if b.target_category == t.target_category] or bottoms
            best_b = None
            best_score = -1.0
            best_tag = "Balanced"
            best_b_col = t_col
            for b in matching_bottoms[:80]:
                b_col = self._get_item_color(b)
                p_score, tag = _color_pair_score(t_col, b_col)
                b_bonus, _ = self._personalization_bonus(b, b_col, body_profile, user_tone, occasion)
                total = min(0.99, 0.72 * p_score + 0.5 * (t_bonus + b_bonus) + (0.06 if (t.is_hd and b.is_hd) else 0.0))
                if total > best_score:
                    best_score = total
                    best_b = b
                    best_tag = tag
                    best_b_col = b_col
            if best_b is None:
                continue
            reason = f"{best_tag}: {t_col.display_name} {t.article_type} + {best_b_col.display_name} {best_b.article_type}"
            if t_reasons:
                reason += f" ({', '.join(t_reasons)})"
            pairs.append(
                (
                    best_score,
                    {
                        "outfit_id": f"{t.product_id}+{best_b.product_id}",
                        "title": f"{t.product_name} + {best_b.product_name}",
                        "target_category": t.target_category,
                        "compatibility_score": int(round(best_score * 100)),
                        "harmony_tag": best_tag,
                        "reason": reason,
                        "top": self._serialize_item(t, t_col),
                        "bottom": self._serialize_item(best_b, best_b_col),
                    },
                )
            )

        pairs.sort(key=lambda kv: (-kv[0], kv[1]["outfit_id"]))
        # Diversify across bottoms/tops where possible
        outfits: list[dict[str, Any]] = []
        used_tops: set[str] = set()
        for _, entry in pairs:
            tid = entry["top"]["product_id"]
            if tid in used_tops:
                continue
            used_tops.add(tid)
            outfits.append(entry)
            if len(outfits) >= max(1, min(12, int(limit))):
                break

        return {
            "target_category": eff_cat or "All",
            "occasion": occasion,
            "personalization": {
                "body_build": (body_profile or {}).get("body_scale_category", "unknown"),
                "user_tone": user_tone or {},
            },
            "outfits": outfits,
        }

    def recommend_similar(
        self,
        product_id: str,
        *,
        hd_only: bool = False,
        limit: int = 6,
    ) -> dict[str, Any]:
        """Recommend visually/stylistically similar items in the same category and garment slot."""
        anchor = self.loader.get_item(product_id)
        anchor_col = self._get_item_color(anchor)
        candidates = self.loader.list_items(
            target_category=anchor.target_category,
            clothing_type=anchor.clothing_type,
            hd_only=hd_only,
        )
        scored: list[tuple[float, dict[str, Any]]] = []
        for cand in candidates[:400]:
            if cand.product_id == anchor.product_id:
                continue
            c_col = self._get_item_color(cand)
            score = 0.40
            if cand.article_type.casefold() == anchor.article_type.casefold():
                score += 0.25
            if c_col.family == anchor_col.family:
                score += 0.22
            elif c_col.warmth == anchor_col.warmth:
                score += 0.12
            if cand.is_hd:
                score += 0.08
            score = min(0.99, score)
            scored.append(
                (
                    score,
                    {
                        **self._serialize_item(cand, c_col),
                        "similarity_score": int(round(score * 100)),
                        "reason": f"Similar {cand.target_category} {cand.article_type} ({c_col.display_name})",
                    },
                )
            )
        scored.sort(key=lambda kv: (-kv[0], not kv[1]["is_hd"], kv[1]["product_id"]))
        return {
            "anchor_product_id": anchor.product_id,
            "similar_items": [entry for _, entry in scored[: max(1, min(20, int(limit)))]],
        }
