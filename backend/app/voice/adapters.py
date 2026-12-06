"""Lightweight local ASR/TTS adapter interfaces (zero heavy downloads on import)."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod

from app.voice.models import (
    SpeechSynthesisResult,
    SpeechTranscriptionResult,
    VoiceCapabilityStatus,
)


class VoiceBackendNotConfiguredError(RuntimeError):
    """Raised when dedicated local ASR/TTS engines are invoked without installed weights/libs."""


class BaseASRAdapter(ABC):
    """Abstract Speech-to-Text adapter interface."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when underlying local ASR runtime dependencies are installed."""
        ...

    @abstractmethod
    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language_hint: str | None = None,
    ) -> SpeechTranscriptionResult:
        """Transcribe audio bytes to Unicode text in en, hi, or hinglish."""
        ...


class BaseTTSAdapter(ABC):
    """Abstract Text-to-Speech adapter interface."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when underlying local TTS runtime dependencies are installed."""
        ...

    @abstractmethod
    def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
    ) -> SpeechSynthesisResult:
        """Convert validated assistant answer text into speech audio bytes."""
        ...


class WhisperLocalAdapter(BaseASRAdapter):
    """Lightweight placeholder/interface for future offline Whisper ASR integration."""

    def __init__(self, model_name: str = "openai/whisper-large-v3") -> None:
        self.model_name = model_name

    def is_available(self) -> bool:
        return bool(
            importlib.util.find_spec("faster_whisper") or importlib.util.find_spec("whisper")
        )

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language_hint: str | None = None,
    ) -> SpeechTranscriptionResult:
        if not audio_bytes:
            raise ValueError("audio_bytes must not be empty.")
        if not self.is_available():
            raise VoiceBackendNotConfiguredError(
                f"Dedicated local Whisper ASR runtime for {self.model_name!r} is not installed; "
                "use browser Web Speech input with manual transcript editing in Milestone 8."
            )
        raise VoiceBackendNotConfiguredError(
            "Local Whisper model execution requires explicit server-side weight configuration."
        )


class IndicTTSAdapter(BaseTTSAdapter):
    """Lightweight placeholder/interface for future AI4Bharat / Coqui TTS integration."""

    def __init__(self, model_name: str = "ai4bharat/indic-parler-tts") -> None:
        self.model_name = model_name

    def is_available(self) -> bool:
        return bool(importlib.util.find_spec("TTS") or importlib.util.find_spec("parler_tts"))

    def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
    ) -> SpeechSynthesisResult:
        if not text.strip():
            raise ValueError("text must not be empty.")
        if not self.is_available():
            raise VoiceBackendNotConfiguredError(
                f"Dedicated local TTS runtime for {self.model_name!r} is not installed; "
                "use browser speechSynthesis playback in Milestone 8."
            )
        raise VoiceBackendNotConfiguredError(
            "Local TTS model execution requires explicit server-side weight configuration."
        )


def get_voice_capability_status() -> VoiceCapabilityStatus:
    """Inspect optional local ASR/TTS runtime availability safely without loading models."""
    asr = WhisperLocalAdapter()
    tts = IndicTTSAdapter()
    return VoiceCapabilityStatus(
        asr_provider="whisper_local_adapter",
        asr_available=asr.is_available(),
        tts_provider="indic_tts_adapter",
        tts_available=tts.is_available(),
    )
