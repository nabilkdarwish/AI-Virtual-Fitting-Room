"""Bilingual (English + Egyptian Arabic) voice command interpreter (`voice_controller.py`).

Design
------
The mirror understands a small, closed set of control intents, so a deterministic
rule-based parser is used instead of a heavy NLP model:

* zero GPU memory and < 1 ms per command (the GPU stays free for try-on inference),
* fully predictable behaviour during a live demo (no hallucinated actions),
* easy to extend: add keywords to a rule, or swap `parse_command` for an NLU model later.

Matching is done on a normalized transcript:
* English keywords must match whole words ("top" never matches inside "stop" / "laptop").
* Arabic text is normalized (hamza / taa-marbuta / alef-maqsura / diacritics) and keywords
  must start at a word boundary, optionally after a common prefix (و / ف / ب / ال / لل ...).
* Catalog filters (category + clothing type + color) are extracted together, so
  "عاوز بنطلون رجالي كحلي" or "men navy pants" set all three filters in one command.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")
_AR_CHAR_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})
_PUNCT = re.compile(r"[^\w\s\u0600-\u06FF]+", re.UNICODE)
_SPACES = re.compile(r"\s+")
_AR_PREFIX = r"(?:وال|بال|فال|كال|لل|ال|و|ف|ب|ل)?"


def normalize_transcript(text: str) -> str:
    """Lower-case, strip punctuation and unify Arabic letter variants."""
    t = (text or "").casefold()
    t = _AR_DIACRITICS.sub("", t)
    t = t.translate(_AR_CHAR_MAP)
    t = t.replace("-", " ").replace("_", " ")
    t = _PUNCT.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def _is_arabic(word: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" for ch in word)


def _compile_keywords(keywords: tuple[str, ...]) -> re.Pattern[str]:
    parts: list[str] = []
    for kw in keywords:
        norm = normalize_transcript(kw)
        if not norm:
            continue
        esc = re.escape(norm).replace(r"\ ", r"\s+")
        if _is_arabic(norm):
            # Word-start boundary + optional Arabic prefix; suffixes allowed (بعده / بعدها / بعدو).
            parts.append(rf"(?:^|(?<=\s)){_AR_PREFIX}{esc}")
        else:
            parts.append(rf"(?<![a-z0-9]){esc}(?![a-z0-9])")
    return re.compile("|".join(parts) if parts else r"(?!x)x")


@dataclass(frozen=True)
class VoiceAction:
    """Structured action produced from a spoken transcript."""

    # next | prev | set_category | set_type | set_color | set_filters | show_catalog | set_view |
    # toggle_fullscreen | start_mirror | stop_mirror | snapshot | reset | set_render_mode | help | unknown
    action: str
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


@dataclass(frozen=True)
class _Rule:
    action: str
    params: dict[str, Any]
    message: str
    pattern: re.Pattern[str]
    examples: tuple[str, ...]


def _rule(action: str, params: dict[str, Any], message: str, *keywords: str) -> _Rule:
    return _Rule(action, params, message, _compile_keywords(tuple(keywords)), tuple(keywords[:3]))


# ---- Control rules: evaluated IN ORDER, first match wins ----
_CONTROL_RULES: tuple[_Rule, ...] = (
    _rule("help", {}, "Voice commands: next, previous, pants, tops, boys, girls, men, women, navy, split, "
          "side by side, fullscreen, snapshot, reset, catalog, start / stop camera.",
          "help", "commands", "what can i say", "مساعده", "الاوامر", "اوامر"),
    _rule("toggle_fullscreen", {"fullscreen": False}, "Exited fullscreen mirror.",
          "exit fullscreen", "exit full screen", "close fullscreen", "small screen", "exit",
          "صغر الشاشه", "اخرج من ملء الشاشه", "اخرج"),
    _rule("toggle_fullscreen", {"fullscreen": True}, "Enabled fullscreen mirror.",
          "fullscreen", "full screen", "maximize", "ملء الشاشه", "كبر الشاشه", "شاشه كامله"),
    _rule("stop_mirror", {}, "Stopped live mirror.",
          "stop camera", "stop mirror", "close camera", "turn off camera", "camera off", "stop",
          "اقفل الكاميرا", "قفل الكاميرا", "وقف الكاميرا", "ايقاف", "وقف", "اقفل"),
    _rule("start_mirror", {"source_mode": "kids_photo"}, "Switched to Kids studio model.",
          "kids model", "kid model", "child model", "kids photo", "موديل اطفال", "موديل الاطفال", "موديل طفل"),
    _rule("start_mirror", {"source_mode": "adult_photo"}, "Switched to Adult studio model.",
          "adult model", "adult photo", "studio model", "موديل كبير", "موديل الكبار", "الموديل"),
    _rule("start_mirror", {"source_mode": "webcam"}, "Started live webcam mirror.",
          "start camera", "start mirror", "open camera", "turn on camera", "camera on", "live camera", "start",
          "افتح الكاميرا", "شغل الكاميرا", "شغل المرايه", "ابدا", "شغل", "افتح"),
    _rule("snapshot", {}, "Captured lookbook snapshot.",
          "snapshot", "take photo", "take a photo", "take picture", "take a picture", "capture", "screenshot",
          "save look", "save", "صورني", "صور", "لقطه", "احفظ", "التقط"),
    _rule("reset", {}, "Cleared active outfit.",
          "reset", "clear", "remove", "take off", "امسح", "شيل", "الغاء", "تصفير", "ريست"),
    _rule("show_catalog", {}, "Showing the full catalog (all filters cleared).",
          "back to catalog", "return to catalog", "catalog", "catalogue", "show all", "all items", "everything", "all",
          "ارجع للكتالوج", "الكتالوج", "كتالوج", "كل الملابس", "كل الهدوم", "الكل"),
    _rule("set_view", {"view_mode": "split"}, "Switched to Split Before/After view.",
          "split", "before and after", "before after", "compare", "comparison",
          "قبل وبعد", "مقارنه", "قارن", "نصين"),
    _rule("set_view", {"view_mode": "side_by_side"}, "Switched to Side-by-Side view.",
          "side by side", "جنب بعض"),
    _rule("set_view", {"view_mode": "mirror"}, "Switched to Full Mirror view.",
          "mirror view", "normal view", "mirror mode", "single view", "mirror", "وضع المرايه", "المرايه", "مرايه", "مراه"),
    _rule("set_render_mode", {"render_mode": "fast"}, "Switched to Fast Geometric mode.",
          "fast mode", "fast", "speed mode", "cpu mode", "geometric", "الوضع السريع", "سريع"),
    _rule("set_render_mode", {"render_mode": "ai"}, "Switched to AI Neural mode.",
          "ai mode", "neural", "high quality", "quality mode", "gpu mode", "ذكاء", "جوده عاليه", "الجوده"),
    _rule("next", {}, "Switched to next garment.",
          "next", "next item", "forward", "skip", "التالي", "اللي بعد", "الي بعد", "بعد"),
    _rule("prev", {}, "Switched to previous garment.",
          "previous", "prev", "back", "go back", "last one", "السابق", "اللي قبل", "الي قبل", "قبل", "ارجع", "رجوع"),
)

# ---- Filter vocabularies (extracted together) ----
_TYPE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Bottoms", _compile_keywords(("pants", "jeans", "trousers", "bottoms", "bottom", "chinos",
                                   "بنطلون", "بناطيل", "بنطال", "جينز", "بنطلونات"))),
    ("Dresses", _compile_keywords(("dress", "dresses", "فستان", "فساتين"))),
    ("Tops", _compile_keywords(("shirt", "shirts", "t shirt", "tshirt", "tee", "sweater", "sweaters", "sweatshirt",
                                "hoodie", "top", "tops", "jacket", "jackets", "blouse",
                                "تيشرت", "تيشيرت", "سويتشيرت", "سويت شيرت", "قميص", "قمصان", "بلوفر",
                                "هودي", "جاكيت", "توب", "بلوزه"))),
)
_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Girls", _compile_keywords(("girls", "girl", "بنات", "بناتي", "بنت"))),
    ("Boys", _compile_keywords(("boys", "boy", "kids", "kid", "children", "child",
                                "ولاد", "اولاد", "ولادي", "اطفال", "صبيان"))),
    ("Women", _compile_keywords(("women", "woman", "womens", "ladies", "female", "حريمي", "حريم", "نسائي", "ستات"))),
    ("Men", _compile_keywords(("men", "man", "mens", "male", "gents", "رجالي", "رجال"))),
)
_COLOR_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Olive", _compile_keywords(("olive", "زيتي"))),
    ("Navy", _compile_keywords(("navy", "كحلي"))),
    ("Burgundy", _compile_keywords(("burgundy", "maroon", "نبيتي"))),
    ("Charcoal", _compile_keywords(("charcoal",))),
    ("Lavender", _compile_keywords(("lavender", "purple", "موف", "بنفسجي"))),
    ("Green", _compile_keywords(("green", "اخضر"))),
    ("Blue", _compile_keywords(("blue", "ازرق"))),
    ("Red", _compile_keywords(("red", "احمر"))),
    ("Black", _compile_keywords(("black", "اسود"))),
    ("White", _compile_keywords(("white", "ابيض"))),
    ("Grey", _compile_keywords(("grey", "gray", "رمادي"))),
    ("Beige", _compile_keywords(("beige", "بيج"))),
    ("Brown", _compile_keywords(("brown", "بني"))),
)


def _first_match(rules: tuple[tuple[str, re.Pattern[str]], ...], text: str) -> str | None:
    for name, pat in rules:
        if pat.search(text):
            return name
    return None


class VoiceCommandController:
    """Maps spoken English & Arabic transcripts into deterministic Virtual Mirror actions."""

    MAX_TRANSCRIPT_LEN = 300

    def parse_command(self, transcript: str) -> VoiceAction:
        raw = (transcript or "").strip()[: self.MAX_TRANSCRIPT_LEN]
        text = normalize_transcript(raw)
        if not text:
            return VoiceAction(action="unknown", transcript=raw, message="Empty voice command.")

        # 1. Catalog filters first when present ("men navy pants" must set filters, not 'next').
        filters: dict[str, str] = {}
        ctype = _first_match(_TYPE_RULES, text)
        cat = _first_match(_CATEGORY_RULES, text)
        color = _first_match(_COLOR_RULES, text)
        if ctype:
            filters["clothing_type"] = ctype
        if cat:
            filters["category"] = cat
        if color:
            filters["color"] = color

        # 2. Control intents (ordered). Navigation words only win when no filter was spoken.
        for rule in _CONTROL_RULES:
            if filters and (
                rule.action in ("next", "prev", "set_view", "show_catalog")
                or (rule.action == "start_mirror" and rule.params.get("source_mode") == "webcam")
            ):
                continue
            if rule.pattern.search(text):
                return VoiceAction(action=rule.action, params=dict(rule.params), transcript=raw, message=rule.message)

        if filters:
            if len(filters) == 1:
                key, val = next(iter(filters.items()))
                action = {"clothing_type": "set_type", "category": "set_category", "color": "set_color"}[key]
                label = {"clothing_type": "type", "category": "category", "color": "color"}[key]
                return VoiceAction(action=action, params=dict(filters), transcript=raw,
                                   message=f"Filtered catalog by {label}: {val}.")
            desc = ", ".join(f"{v}" for v in filters.values())
            return VoiceAction(action="set_filters", params=dict(filters), transcript=raw,
                               message=f"Filtered catalog: {desc}.")

        return VoiceAction(
            action="unknown",
            transcript=raw,
            message=f"Unrecognized voice command: '{raw}'. Try 'next', 'pants', 'boys', 'split', or 'snapshot'.",
        )

    @staticmethod
    def supported_commands() -> list[dict[str, Any]]:
        """Describe supported intents (used by `GET /api/voice/commands`)."""
        out: list[dict[str, Any]] = [
            {"action": r.action, "params": dict(r.params), "examples": list(r.examples)} for r in _CONTROL_RULES
        ]
        out.append({"action": "set_type", "params": {}, "examples": ["pants", "tops", "بنطلون"]})
        out.append({"action": "set_category", "params": {}, "examples": ["men", "girls", "اطفال"]})
        out.append({"action": "set_color", "params": {}, "examples": ["navy", "olive", "كحلي"]})
        return out
