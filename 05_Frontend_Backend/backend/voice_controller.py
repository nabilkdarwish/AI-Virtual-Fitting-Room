"""Bilingual (English + Egyptian Arabic) voice command interpreter (`voice_controller.py`)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _normalize_text(raw: str) -> str:
    """Normalize English case & common Arabic orthographic variations (أ/إ/آ->ا, ى->ي, ة->ه)."""
    text = (raw or "").strip().casefold()
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)  # Strip Arabic diacritics
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _matches_any(norm_text: str, keywords: tuple[str, ...]) -> bool:
    """Match keywords on full word/phrase boundaries with Arabic article/preposition prefix support."""
    if not norm_text:
        return False
    for kw in keywords:
        nkw = _normalize_text(kw)
        if not nkw:
            continue
        if _ARABIC_RE.search(nkw) and " " not in nkw:
            # Allow Arabic proclitics/prefixes (و، ف، ب، ك، ل + ال/لل) at start of word only
            pattern = r"(?<!\w)(?:[وفبكل])?(?:ال|لل)?" + re.escape(nkw) + r"(?!\w)"
        else:
            pattern = r"(?<!\w)" + re.escape(nkw) + r"(?!\w)"
        if re.search(pattern, norm_text):
            return True
    return False


@dataclass(frozen=True)
class VoiceAction:
    """Structured action produced from a spoken transcript."""

    action: str  # next | prev | set_category | set_type | set_color | set_view | toggle_fullscreen | start_mirror | stop_mirror | snapshot | reset | set_render_mode | recommend_outfit | unknown
    params: dict[str, Any] = field(default_factory=dict)
    transcript: str = ""
    message: str = ""
    language: str = "en"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "params": dict(self.params),
            "transcript": self.transcript,
            "message": self.message,
            "language": self.language,
        }


_COLOR_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("olive", "olive green", "زيتي"), "Olive"),
    (("green", "اخضر"), "Green"),
    (("navy", "navy blue", "كحلي"), "Navy"),
    (("royal blue", "dark indigo", "indigo", "blue", "ازرق"), "Blue"),
    (("burgundy", "maroon", "نبيتي"), "Burgundy"),
    (("red", "احمر"), "Red"),
    (("black", "اسود"), "Black"),
    (("white", "off white", "ابيض"), "White"),
    (("charcoal", "فحمي"), "Charcoal"),
    (("grey", "gray", "رمادي", "رصاصي"), "Grey"),
    (("lavender", "purple", "موف", "بنفسجي"), "Lavender"),
    (("beige", "khaki", "بيج", "كاكي"), "Beige"),
)


class VoiceCommandController:
    """Maps spoken English & Arabic voice transcripts into deterministic Virtual Mirror actions."""

    def parse_command(self, transcript: str) -> VoiceAction:
        raw = (transcript or "").strip()
        lang = "ar" if _ARABIC_RE.search(raw) else "en"
        text = _normalize_text(raw)
        if not text:
            return VoiceAction(action="unknown", transcript=raw, message="Empty voice command.", language=lang)

        # 1. Camera / Mirror Start & Stop (specific multi-word commands first)
        if _matches_any(
            text,
            (
                "start camera",
                "start mirror",
                "open camera",
                "live camera",
                "افتح الكاميرا",
                "شغل الكاميرا",
                "افتح المرايه",
                "شغل المرايه",
                "ابدا",
            ),
        ):
            return VoiceAction(
                action="start_mirror",
                params={"source_mode": "webcam"},
                transcript=raw,
                message="Started live webcam mirror.",
                language=lang,
            )
        if _matches_any(
            text,
            (
                "adult photo",
                "adult model",
                "صوره شاب",
                "نموذج شاب",
                "موديل كبير",
            ),
        ):
            return VoiceAction(
                action="start_mirror",
                params={"source_mode": "adult_photo"},
                transcript=raw,
                message="Switched to Adult Studio model.",
                language=lang,
            )
        if _matches_any(
            text,
            (
                "kids photo",
                "kids model",
                "kid model",
                "صوره طفل",
                "موديل اطفال",
            ),
        ):
            return VoiceAction(
                action="start_mirror",
                params={"source_mode": "kids_photo"},
                transcript=raw,
                message="Switched to Kids Studio model.",
                language=lang,
            )
        if _matches_any(
            text,
            (
                "stop camera",
                "stop mirror",
                "close camera",
                "turn off camera",
                "اقفل الكاميرا",
                "وقف الكاميرا",
                "اقفل المرايه",
                "ايقاف",
            ),
        ):
            return VoiceAction(
                action="stop_mirror",
                transcript=raw,
                message="Stopped live mirror.",
                language=lang,
            )

        # 2. Personalized Fashion Recommendations (PDF Topic 3 core requirement)
        if _matches_any(
            text,
            (
                "recommend",
                "recommend outfit",
                "suggest outfit",
                "match outfit",
                "style me",
                "full outfit",
                "اقترح",
                "اقترحلي",
                "رشح",
                "رشحلي",
                "نسق",
                "نسقلي",
                "طقم كامل",
                "طقم لايق",
            ),
        ):
            return VoiceAction(
                action="recommend_outfit",
                transcript=raw,
                message="Applied personalized outfit recommendation.",
                language=lang,
            )

        # 3. View modes & Fullscreen (specific before single words)
        if _matches_any(text, ("side by side", "جنب بعض")):
            return VoiceAction(
                action="set_view",
                params={"view_mode": "side_by_side"},
                transcript=raw,
                message="Switched to Side-by-Side view.",
                language=lang,
            )
        if _matches_any(text, ("hologram", "holographic", "هولوجرام", "هولوجرافي")):
            return VoiceAction(
                action="set_view",
                params={"view_mode": "hologram"},
                transcript=raw,
                message="Switched to 4-Way Holographic mirror view.",
                language=lang,
            )
        if _matches_any(text, ("split", "before and after", "compare", "مقارنه", "نصين", "قبل وبعد")):
            return VoiceAction(
                action="set_view",
                params={"view_mode": "split"},
                transcript=raw,
                message="Switched to Split Before/After view.",
                language=lang,
            )
        if _matches_any(text, ("exit full", "exit fullscreen", "normal view", "mirror view", "صغر الشاشه", "وضع المرايه")):
            return VoiceAction(
                action="set_view",
                params={"view_mode": "mirror"},
                transcript=raw,
                message="Switched to Full Mirror view.",
                language=lang,
            )
        if _matches_any(text, ("fullscreen", "full screen", "ملء الشاشه", "كبر الشاشه")):
            return VoiceAction(
                action="toggle_fullscreen",
                params={"fullscreen": True},
                transcript=raw,
                message="Enabled fullscreen mirror.",
                language=lang,
            )

        # 4. Render quality toggle
        if _matches_any(text, ("fast mode", "geometric", "cpu mode", "الوضع السريع", "سريع")):
            return VoiceAction(
                action="set_render_mode",
                params={"render_mode": "fast"},
                transcript=raw,
                message="Switched to Fast Geometric mode.",
                language=lang,
            )
        if _matches_any(text, ("ai mode", "neural", "neural mode", "high quality", "وضع الذكاء", "جوده عاليه")):
            return VoiceAction(
                action="set_render_mode",
                params={"render_mode": "ai"},
                transcript=raw,
                message="Switched to AI Neural mode.",
                language=lang,
            )

        # 5. Snapshot / Capture
        if _matches_any(text, ("snapshot", "take photo", "capture", "screenshot", "save look", "صور", "صورني", "لقطه", "احفظ")):
            return VoiceAction(
                action="snapshot",
                transcript=raw,
                message="Captured lookbook snapshot.",
                language=lang,
            )

        # 6. Reset / Clear outfit
        if _matches_any(text, ("reset", "clear outfit", "remove outfit", "clear", "امسح", "شيل اللبس", "الغاء", "تصفير")):
            return VoiceAction(
                action="reset",
                transcript=raw,
                message="Cleared active outfit.",
                language=lang,
            )

        # 7. Clothing Types (Tops / Bottoms / Dresses)
        if _matches_any(text, ("pants", "jeans", "trousers", "bottoms", "bottom", "بنطلون", "بناطيل", "جينز")):
            return VoiceAction(
                action="set_type",
                params={"clothing_type": "Bottoms"},
                transcript=raw,
                message="Filtered catalog to Bottoms.",
                language=lang,
            )
        if _matches_any(text, ("dresses", "dress", "فستان", "فساتين")):
            return VoiceAction(
                action="set_type",
                params={"clothing_type": "Dresses"},
                transcript=raw,
                message="Filtered catalog to Dresses.",
                language=lang,
            )
        if _matches_any(
            text,
            ("shirts", "shirt", "sweater", "sweaters", "sweatshirt", "tops", "top", "jacket", "تيشرت", "تيشيرت", "سويتشيرت", "قميص", "بلوفر"),
        ):
            return VoiceAction(
                action="set_type",
                params={"clothing_type": "Tops"},
                transcript=raw,
                message="Filtered catalog to Tops.",
                language=lang,
            )

        # 8. Target Categories (Boys / Girls / Women / Men / All)
        if _matches_any(text, ("boys", "boy", "kids", "kid", "اولاد", "ولادي", "اطفال")):
            return VoiceAction(
                action="set_category",
                params={"category": "Boys"},
                transcript=raw,
                message="Switched category to Boys.",
                language=lang,
            )
        if _matches_any(text, ("girls", "girl", "بنات", "بناتي")):
            return VoiceAction(
                action="set_category",
                params={"category": "Girls"},
                transcript=raw,
                message="Switched category to Girls.",
                language=lang,
            )
        if _matches_any(text, ("women", "woman", "ladies", "حريمي", "نسائي", "سيدات")):
            return VoiceAction(
                action="set_category",
                params={"category": "Women"},
                transcript=raw,
                message="Switched category to Women.",
                language=lang,
            )
        if _matches_any(text, ("men", "man", "mens", "رجالي", "رجال")):
            return VoiceAction(
                action="set_category",
                params={"category": "Men"},
                transcript=raw,
                message="Switched category to Men.",
                language=lang,
            )
        if _matches_any(text, ("all", "show all", "الكل", "كل الملابس")):
            return VoiceAction(
                action="set_category",
                params={"category": "All"},
                transcript=raw,
                message="Showing all categories.",
                language=lang,
            )

        # 9. Color filtering (checked BEFORE generic navigation so "تغيير اللون احمر" matches Red, not next)
        for keywords, color_name in _COLOR_RULES:
            if _matches_any(text, keywords):
                return VoiceAction(
                    action="set_color",
                    params={"color": color_name},
                    transcript=raw,
                    message=f"Filtered catalog by color: {color_name}.",
                    language=lang,
                )

        # 10. Navigation (Next / Previous item)
        if _matches_any(text, ("next", "next item", "next garment", "التالي", "اللي بعده", "الي بعده", "بعده", "بدل", "غير", "تغيير")):
            return VoiceAction(
                action="next",
                transcript=raw,
                message="Switched to next garment.",
                language=lang,
            )
        if _matches_any(text, ("previous", "prev", "back", "السابق", "اللي قبله", "الي قبله", "ارجع", "قبله")):
            return VoiceAction(
                action="prev",
                transcript=raw,
                message="Switched to previous garment.",
                language=lang,
            )

        return VoiceAction(
            action="unknown",
            transcript=raw,
            message=f"Unrecognized voice command: '{raw}'. Try 'next', 'recommend outfit', 'pants', 'boys', 'hologram', or 'snapshot'.",
            language=lang,
        )
