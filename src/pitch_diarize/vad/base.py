"""Base classes for Voice Activity Detection."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

from pitch_diarize.audio.loader import AudioData


@dataclass
class SpeechSegment:
    """A continuous segment of detected speech."""

    start_time: float  # Start time in seconds
    end_time: float  # End time in seconds

    @property
    def duration(self) -> float:
        """Duration of the segment in seconds."""
        return self.end_time - self.start_time

    def __repr__(self) -> str:
        return f"SpeechSegment({self.start_time:.2f}s - {self.end_time:.2f}s)"


class BaseVAD(ABC):
    """Abstract base class for VAD implementations."""

    @abstractmethod
    def detect_speech(self, audio: AudioData) -> List[SpeechSegment]:
        """
        Detect speech segments in audio.

        Args:
            audio: AudioData to analyze.

        Returns:
            List of SpeechSegment objects representing detected speech regions.
        """
        pass
