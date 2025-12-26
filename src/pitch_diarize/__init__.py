"""
pitch_diarize - Speaker diarization using pitch analysis for 2-speaker conversations.

This library identifies Speaker A vs Speaker B in audio conversations by analyzing
pitch differences. Output is prepared for transcription APIs like OpenAI Whisper.

Example usage:
    >>> from pitch_diarize import Diarizer
    >>> diarizer = Diarizer()
    >>> result = diarizer.diarize("conversation.mp3")
    >>> for segment in result.segments:
    ...     print(f"{segment.speaker}: {segment.start:.2f}s - {segment.end:.2f}s")
    >>> print(result.to_json())
"""

from pitch_diarize.core.config import (
    ClusteringConfig,
    DiarizationConfig,
    PitchConfig,
    VADConfig,
)
from pitch_diarize.core.diarizer import Diarizer
from pitch_diarize.exceptions import (
    AudioLoadError,
    InsufficientDataError,
    NoSpeechDetectedError,
    PitchDiarizeError,
    SingleSpeakerWarning,
)
from pitch_diarize.output.formatters import SRTFormatter, WhisperFormatter
from pitch_diarize.output.segments import DiarizedSegment, DiarizationResult

__version__ = "0.1.0"

__all__ = [
    # Main class
    "Diarizer",
    # Configuration
    "DiarizationConfig",
    "VADConfig",
    "PitchConfig",
    "ClusteringConfig",
    # Output types
    "DiarizedSegment",
    "DiarizationResult",
    # Formatters
    "WhisperFormatter",
    "SRTFormatter",
    # Exceptions
    "PitchDiarizeError",
    "AudioLoadError",
    "NoSpeechDetectedError",
    "InsufficientDataError",
    "SingleSpeakerWarning",
]
