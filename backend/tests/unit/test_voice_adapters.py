"""Unit tests for lightweight local voice adapter contracts."""

from __future__ import annotations

import pytest
from app.voice import (
    IndicTTSAdapter,
    VoiceBackendNotConfiguredError,
    WhisperLocalAdapter,
    get_voice_capability_status,
)


def test_voice_capability_status_and_unconfigured_adapters() -> None:
    status = get_voice_capability_status()
    assert status.browser_web_speech_supported_in_ui is True
    assert status.supported_languages == ["en", "hi", "hinglish"]

    asr = WhisperLocalAdapter()
    with pytest.raises(ValueError, match="must not be empty"):
        asr.transcribe(b"")
    if not asr.is_available():
        with pytest.raises(VoiceBackendNotConfiguredError):
            asr.transcribe(b"fake-wav-bytes", language_hint="hi")

    tts = IndicTTSAdapter()
    with pytest.raises(ValueError, match="must not be empty"):
        tts.synthesize("   ")
    if not tts.is_available():
        with pytest.raises(VoiceBackendNotConfiguredError):
            tts.synthesize("PM-Kisan gives Rs. 6000 per year.", language="en")
