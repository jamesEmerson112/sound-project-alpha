"""Output data structures for diarization results."""

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class DiarizedSegment:
    """A speech segment with speaker label."""

    start: float  # Start time in seconds
    end: float  # End time in seconds
    speaker: str  # Speaker label ("Speaker A", "Speaker B")
    confidence: float  # Clustering confidence (0.0 - 1.0)

    @property
    def duration(self) -> float:
        """Duration of the segment in seconds."""
        return self.end - self.start

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def __repr__(self) -> str:
        return (
            f"DiarizedSegment({self.start:.2f}s - {self.end:.2f}s, "
            f"{self.speaker}, conf={self.confidence:.2f})"
        )


@dataclass
class DiarizationResult:
    """Complete diarization result."""

    segments: List[DiarizedSegment]
    audio_duration: float
    num_speakers: int
    speakers: List[str]  # ["Speaker A", "Speaker B"]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (JSON-serializable)."""
        return {
            "segments": [s.to_dict() for s in self.segments],
            "audio_duration": self.audio_duration,
            "num_speakers": self.num_speakers,
            "speakers": self.speakers,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def get_speaker_segments(self, speaker: str) -> List[DiarizedSegment]:
        """Get all segments for a specific speaker."""
        return [s for s in self.segments if s.speaker == speaker]

    def get_speaker_duration(self, speaker: str) -> float:
        """Get total speaking duration for a speaker."""
        return sum(s.duration for s in self.get_speaker_segments(speaker))

    def __repr__(self) -> str:
        return (
            f"DiarizationResult({len(self.segments)} segments, "
            f"{self.num_speakers} speakers, {self.audio_duration:.2f}s)"
        )
