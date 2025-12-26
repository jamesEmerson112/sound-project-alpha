"""Pitch extraction using librosa's pYIN algorithm."""

from dataclasses import dataclass
from typing import Optional

import librosa
import numpy as np

from pitch_diarize.audio.loader import AudioData
from pitch_diarize.vad.base import SpeechSegment


@dataclass
class PitchData:
    """Pitch extraction results for a segment."""

    times: np.ndarray  # Time points in seconds
    f0: np.ndarray  # F0 values in Hz (NaN for unvoiced)
    voiced_flags: np.ndarray  # Boolean flags for voiced frames
    voiced_probs: np.ndarray  # Probability of voicing per frame
    segment: Optional[SpeechSegment] = None  # Associated speech segment


class PitchExtractor:
    """Extract pitch using librosa's pYIN algorithm."""

    def __init__(
        self,
        fmin: float = 50.0,
        fmax: float = 500.0,
        frame_length: int = 2048,
        hop_length: int = 512,
    ):
        """
        Initialize pitch extractor.

        Args:
            fmin: Minimum expected F0 in Hz (default: 50, covers deep male voices).
            fmax: Maximum expected F0 in Hz (default: 500, covers high female voices).
            frame_length: Frame length in samples (default: 2048).
            hop_length: Hop length in samples (default: 512).
        """
        self.fmin = fmin
        self.fmax = fmax
        self.frame_length = frame_length
        self.hop_length = hop_length

    def extract(self, audio: AudioData) -> PitchData:
        """
        Extract pitch from entire audio.

        Args:
            audio: AudioData to analyze.

        Returns:
            PitchData with F0 values and voicing information.
        """
        f0, voiced_flag, voiced_prob = librosa.pyin(
            audio.samples,
            sr=audio.sample_rate,
            fmin=self.fmin,
            fmax=self.fmax,
            frame_length=self.frame_length,
            hop_length=self.hop_length,
        )

        # Compute time axis
        times = librosa.times_like(
            f0,
            sr=audio.sample_rate,
            hop_length=self.hop_length,
        )

        return PitchData(
            times=times,
            f0=f0,
            voiced_flags=voiced_flag,
            voiced_probs=voiced_prob,
        )

    def extract_segment(
        self,
        audio: AudioData,
        segment: SpeechSegment,
    ) -> PitchData:
        """
        Extract pitch for a specific speech segment.

        Args:
            audio: Full AudioData.
            segment: SpeechSegment to analyze.

        Returns:
            PitchData for the segment.
        """
        sr = audio.sample_rate

        # Convert segment times to sample indices
        start_sample = int(segment.start_time * sr)
        end_sample = int(segment.end_time * sr)

        # Extract segment samples
        segment_samples = audio.samples[start_sample:end_sample]

        # Need minimum length for pYIN
        if len(segment_samples) < self.frame_length:
            # Pad with zeros if too short
            segment_samples = np.pad(
                segment_samples,
                (0, self.frame_length - len(segment_samples)),
                mode="constant",
            )

        # Extract pitch
        f0, voiced_flag, voiced_prob = librosa.pyin(
            segment_samples,
            sr=sr,
            fmin=self.fmin,
            fmax=self.fmax,
            frame_length=self.frame_length,
            hop_length=self.hop_length,
        )

        # Compute time axis relative to segment start
        times = (
            librosa.times_like(
                f0,
                sr=sr,
                hop_length=self.hop_length,
            )
            + segment.start_time
        )

        return PitchData(
            times=times,
            f0=f0,
            voiced_flags=voiced_flag,
            voiced_probs=voiced_prob,
            segment=segment,
        )
