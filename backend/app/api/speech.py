"""Speech endpoints: convert recognized text to spoken audio."""

from __future__ import annotations

import io

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas import SpeakRequest
from app.services import tts_service

router = APIRouter(prefix="/api", tags=["speech"])


@router.post("/speak")
def speak(request: SpeakRequest) -> StreamingResponse:
    try:
        audio = tts_service.synthesize(request.text)
    except Exception as exc:  # gTTS raises varied network/HTTP errors
        raise HTTPException(
            status_code=502,
            detail=f"Speech synthesis failed: {exc}",
        )

    return StreamingResponse(
        io.BytesIO(audio),
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": 'inline; filename="speech.mp3"',
            "Cache-Control": "no-store",
        },
    )
