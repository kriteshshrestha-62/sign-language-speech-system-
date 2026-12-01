"""Text-to-speech synthesis for the speech-conversion endpoints."""

from __future__ import annotations

import io

from gtts import gTTS

from app.config import settings


class TTSService:
    def synthesize(self, text: str) -> bytes:
        """Return MP3 audio bytes for the given text."""
        tts = gTTS(
            text=text,
            lang=settings.tts_lang,
            slow=settings.tts_slow,
        )
        buffer = io.BytesIO()
        tts.write_to_fp(buffer)
        return buffer.getvalue()


tts_service = TTSService()
