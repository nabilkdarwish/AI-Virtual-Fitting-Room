"""Bilingual (English + Egyptian Arabic) voice command interpreter (`voice_controller.py`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VoiceAction:
    """Structured action produced from a spoken transcript."""

    action: str  # next | prev | set_category | set_type | set_color | set_view | toggle_fullscreen | start_mirror | stop_mirror | snapshot | reset | set_render_mode | unknown
    params: dict[str, Any] = field(default_factory=dict)
    transcript: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "params": dict(self.params),
            "transcript": self.transcript,
            "message": self.message,
        }


_COLOR_MAP: dict[str, str] = {
    "olive": "Olive",
    "زيتي": "Olive",
    "اخضر": "Green",
    "أخضر": "Green",
    "green": "Green",
    "navy": "Navy",
    "كحلي": "Navy",
    "blue": "Blue",
    "ازرق": "Blue",
    "أزرق": "Blue",
    "burgundy": "Burgundy",
    "نبيتي": "Burgundy",
    "red": "Red",
    "احمر": "Red",
    "أحمر": "Red",
    "black": "Black",
    "اسود": "Black",
    "أسود": "Black",
    "white": "White",
    "ابيض": "White",
    "أبيض": "White",
    "grey": "Grey",
    "gray": "Grey",
    "رمادي": "Grey",
    "charcoal": "Charcoal",
    "lavender": "Lavender",
    "موف": "Lavender",
    "بنفسجي": "Lavender",
}


class VoiceCommandController:
    """Maps spoken English & Arabic voice transcripts into deterministic Virtual Mirror actions."""

    def parse_command(self, transcript: str) -> VoiceAction:
        raw = (transcript or "").strip()
        text = raw.casefold()
        if not text:
            return VoiceAction(action="unknown", transcript=raw, message="Empty voice command.")

        # 1. Navigation (Next / Previous item)
        if any(k in text for k in ("next", "التالي", "اللي بعده", "الي بعده", "غير", "تبديل", "بعده")):
            return VoiceAction(action="next", transcript=raw, message="Switched to next garment.")
        if any(k in text for k in ("previous", "prev", "back", "السابق", "اللي قبله", "الي قبله", "ارجع", "قبله")):
            return VoiceAction(action="prev", transcript=raw, message="Switched to previous garment.")

        # 2. Camera / Mirror Start & Stop
        if any(k in text for k in ("start camera", "start mirror", "open camera", "افتح الكاميرا", "شغل الكاميرا", "ابدأ")):
            return VoiceAction(action="start_mirror", params={"source_mode": "webcam"}, transcript=raw, message="Started live webcam mirror.")
        if any(k in text for k in ("stop camera", "stop mirror", "close camera", "اقفل الكاميرا", "وقف الكاميرا", "ايقاف")):
            return VoiceAction(action="stop_mirror", transcript=raw, message="Stopped live mirror.")

        # 3. Snapshot / Capture
        if any(k in text for k in ("snapshot", "photo", "capture", "screenshot", "صور", "لقطة", "احفظ")):
            return VoiceAction(action="snapshot", transcript=raw, message="Captured lookbook snapshot.")

        # 4. Reset / Clear outfit
        if any(k in text for k in ("reset", "clear", "remove", "امسح", "شيل", "الغاء", "إلغاء", "تصفير")):
            return VoiceAction(action="reset", transcript=raw, message="Cleared active outfit.")

        # 5. View modes & Fullscreen
        if any(k in text for k in ("split", "before", "compare", "مقارنة", "نصين", "قبل وبعد")):
            return VoiceAction(action="set_view", params={"view_mode": "split"}, transcript=raw, message="Switched to Split Before/After view.")
        if any(k in text for k in ("side by side", "side", "جنب بعض")):
            return VoiceAction(action="set_view", params={"view_mode": "side_by_side"}, transcript=raw, message="Switched to Side-by-Side view.")
        if any(k in text for k in ("fullscreen", "full screen", "ملء الشاشة", "كبر الشاشة")):
            return VoiceAction(action="toggle_fullscreen", params={"fullscreen": True}, transcript=raw, message="Enabled fullscreen mirror.")
        if any(k in text for k in ("exit full", "normal view", "mirror view", "مرآة", "صغر الشاشة")):
            return VoiceAction(action="set_view", params={"view_mode": "mirror"}, transcript=raw, message="Switched to Full Mirror view.")

        # 6. Render quality toggle
        if any(k in text for k in ("fast mode", "geometric", "سريع")):
            return VoiceAction(action="set_render_mode", params={"render_mode": "fast"}, transcript=raw, message="Switched to Fast Geometric mode.")
        if any(k in text for k in ("ai mode", "neural", "high quality", "ذكاء", "جودة عالية")):
            return VoiceAction(action="set_render_mode", params={"render_mode": "ai"}, transcript=raw, message="Switched to AI Neural mode.")

        # 7. Clothing Types (Tops / Bottoms / Dresses)
        if any(k in text for k in ("pants", "jeans", "trousers", "bottom", "بنطلون", "بناطيل", "جينز")):
            return VoiceAction(action="set_type", params={"clothing_type": "Bottoms"}, transcript=raw, message="Filtered catalog to Bottoms.")
        if any(k in text for k in ("dress", "فستان", "فساتين")):
            return VoiceAction(action="set_type", params={"clothing_type": "Dresses"}, transcript=raw, message="Filtered catalog to Dresses.")
        if any(k in text for k in ("shirt", "sweater", "sweatshirt", "top", "jacket", "تيشرت", "تيشيرت", "سويتشيرت", "قميص", "بلوفر")):
            return VoiceAction(action="set_type", params={"clothing_type": "Tops"}, transcript=raw, message="Filtered catalog to Tops.")

        # 8. Target Categories (Men / Women / Boys / Girls / All)
        if any(k in text for k in ("boys", "boy", "kid", "kids", "أولاد", "اولاد", "اطفال", "أطفال")):
            return VoiceAction(action="set_category", params={"category": "Boys"}, transcript=raw, message="Switched category to Boys.")
        if any(k in text for k in ("girls", "girl", "بنات", "بناتي")):
            return VoiceAction(action="set_category", params={"category": "Girls"}, transcript=raw, message="Switched category to Girls.")
        if any(k in text for k in ("women", "woman", "حريمي", "نسائي")):
            return VoiceAction(action="set_category", params={"category": "Women"}, transcript=raw, message="Switched category to Women.")
        if any(k in text for k in ("men", "man", "رجالي")):
            return VoiceAction(action="set_category", params={"category": "Men"}, transcript=raw, message="Switched category to Men.")
        if any(k in text for k in ("all", "الكل", "كل الملابس")):
            return VoiceAction(action="set_category", params={"category": "All"}, transcript=raw, message="Showing all categories.")

        # 9. Color filtering
        for kw, color_name in _COLOR_MAP.items():
            if kw in text:
                return VoiceAction(
                    action="set_color",
                    params={"color": color_name},
                    transcript=raw,
                    message=f"Filtered catalog by color: {color_name}.",
                )

        return VoiceAction(
            action="unknown",
            transcript=raw,
            message=f"Unrecognized voice command: '{raw}'. Try 'next', 'pants', 'boys', 'split', or 'snapshot'.",
        )
