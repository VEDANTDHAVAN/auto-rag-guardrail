"""
Audio Parser using Whisper.
Converts audio into timestamped text segments.
"""

from typing import Dict, List

import whisper

_model = whisper.load_model("base")


def parse_audio(audio_path: str) -> List[Dict]:
    """
    Returns list of segments:
        {
          "text": str,
          "start": float,
          "end": float,
        }
    """
    result = _model.transcribe(audio_path)

    segments = []
    for seg in result["segments"]:
        text = seg["text"].strip()
        if len(text) < 20:
            continue

        segments.append(
            {
                "text": text,
                "start": seg["start"],
                "end": seg["end"],
            }
        )

    return segments
