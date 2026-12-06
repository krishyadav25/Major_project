"""Typed contracts for local ASR/TTS speech adapters aligned with SRS."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class VoiceCapabilityStatus(BaseModel):
    """Availability status of optional dedicated local speech backends."""

    asr_provider: str = "whisper_placeholder"
    asr_available: bool = False
    tts_provider: str = "ai4bharat_coqui_placeholder"
    tts_available: bool = False
    supported_languages: list[str] = Field(default_factory=lambda: ["en", "hi", "hinglish"])
    browser_web_speech_supported_in_ui: bool = True
    notes: str = (
        "Dedicated local Whisper ASR / AI4Bharat TTS packages are not installed in the "
        "lightweight local runtime; the UI uses browser Web Speech APIs with editable transcripts."
    )


class SpeechTranscriptionResult(BaseModel):
    """Output emitted by a dedicated local ASR adapter."""

    transcript: str
    detected_language: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model_name: str
    latency_ms: float = Field(default=0.0, ge=0.0)


class SpeechSynthesisResult(BaseModel):
    """Output emitted by a dedicated local TTS adapter."""

    audio_bytes: bytes = b""
    media_type: Literal["audio/wav", "audio/mpeg"] = "audio/wav"
    language: str
    model_name: str
    latency_ms: float = Field(default=0.0, ge=0.0)
