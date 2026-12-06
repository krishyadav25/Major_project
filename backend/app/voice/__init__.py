"""Lightweight local voice adapter abstractions (ASR/TTS boundaries)."""

from app.voice.adapters import (
    BaseASRAdapter,
    BaseTTSAdapter,
    IndicTTSAdapter,
    VoiceBackendNotConfiguredError,
    WhisperLocalAdapter,
    get_voice_capability_status,
)
from app.voice.models import (
    SpeechSynthesisResult,
    SpeechTranscriptionResult,
    VoiceCapabilityStatus,
)

__all__ = [
    "BaseASRAdapter",
    "BaseTTSAdapter",
    "IndicTTSAdapter",
    "SpeechSynthesisResult",
    "SpeechTranscriptionResult",
    "VoiceBackendNotConfiguredError",
    "VoiceCapabilityStatus",
    "WhisperLocalAdapter",
    "get_voice_capability_status",
]
