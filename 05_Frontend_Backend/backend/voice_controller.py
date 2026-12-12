"""Voice command parsing and optional laptop microphone capture."""

from __future__ import annotations

from typing import Callable

try:
    import speech_recognition as sr
except ImportError:
    sr = None

from .application_config import settings


class VoiceController:
    _COMMANDS = {
        "next": "NEXT",
        "previous": "PREVIOUS",
        "change color": "CHANGE_COLOR",
        "try outfit": "TRY_OUTFIT",
        "try on": "TRY_OUTFIT",
        "fullscreen": "FULLSCREEN",
        "split view": "SPLIT_VIEW",
        "mirror view": "FULL_MIRROR",
        "stop": "STOP",
        "start": "START",
    }

    def __init__(self, enabled: bool | None = None) -> None:
        self.enabled = settings.enable_voice_control if enabled is None else enabled
        self.language = settings.voice_language

    def parse_command(self, text: str) -> dict[str, str | None]:
        normalized = text.strip().lower()
        if not normalized:
            return {"text": text, "command": None}
        for phrase, command in sorted(self._COMMANDS.items(), key=lambda item: -len(item[0])):
            if phrase in normalized:
                return {"text": text, "command": command}
        return {"text": text, "command": "UNKNOWN"}

    def listen_once(
        self,
        on_command: Callable[[dict[str, str | None]], None] | None = None,
    ) -> dict[str, str | None]:
        if not self.enabled:
            return {"text": "", "command": "DISABLED"}
        if sr is None:
            return {"text": "", "command": "UNAVAILABLE"}
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = settings.voice_energy_threshold
        try:
            with sr.Microphone() as microphone:
                recognizer.adjust_for_ambient_noise(microphone, duration=0.5)
                audio = recognizer.listen(microphone, phrase_time_limit=5)
            text = recognizer.recognize_google(audio, language=self.language)
        except (sr.RequestError, sr.UnknownValueError, OSError, AttributeError):
            return {"text": "", "command": "LISTENING_ERROR"}
        result = self.parse_command(text)
        if on_command is not None:
            on_command(result)
        return result